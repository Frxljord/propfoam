// test_twin: one SIMPLE iteration of the GPU twin vs OpenFOAM (gfSimpleFoam + kOmegaSSTGammaDump dumps).
// Starts from OF time START (fields + phi), runs one iteration, and compares every named stage with DUMP/<START+1>.
// usage: test_twin CASE START [N]   (runs N consecutive iterations from START, compares the last one)
#include "../src/dumpref.hpp"
#include "../src/simple.cuh"
#include <cstdio>
#include <functional>
using namespace gf;

struct Row { std::string stage, name; double rel, relElem; double tol; bool ok; };
static std::vector<Row> rows;

int main(int argc, char** argv)
{
    if (argc < 3) { std::fprintf(stderr, "usage: test_twin CASE START\n"); return 2; }
    const std::string cs = argv[1], start = argv[2];
    const int nRun = argc > 3 ? std::stoi(argv[3]) : 1;   // compare the last of nRun consecutive iterations
    const int it = std::stoi(start) + nRun;
    Mesh hm; hm.read(cs, "rotatingZone");
    CaseConfig cfg = readCaseConfig(cs);
    Simple S(hm, cs, start, cfg);
    S.iter = it - 1;
    // Pklim is a model member (not written to disk); in the reference run it carries over from the previous iteration
    if (nRun == 1) { DumpDir P; if (P.open(cs + "/dump/" + start) && P.has("G.Pklim")) { S.Pklim.upload(P.get("G.Pklim").v); std::printf("Pklim preloaded from dump/%s\n", start.c_str()); } }
    DumpDir D; if (!D.open(cs + "/dump/" + std::to_string(it))) { std::fprintf(stderr, "no dump for iteration %d\n", it); return 2; }
    const int nC = hm.nCells, nI = hm.nInternalFaces, nB = hm.nBFaces();

    auto cmpCells = [&](const std::string& st, const std::string& name, const std::vector<double>& soa, int nc, double tol) {
        if (!D.has(name)) { std::printf("  [missing ref %s]\n", name.c_str()); return; }
        DumpArray R = D.get(name); Cmp c = compareSoA(soa, R, nC, nc);
        if (c.rel > tol && c.worst >= 0) { std::printf("  worst %s[%ld]: gf", name.c_str(), c.worst); for (int k = 0; k < nc; ++k) std::printf(" %.9g", soa[size_t(k) * nC + c.worst]); std::printf(" | of"); for (int k = 0; k < nc; ++k) std::printf(" %.9g", R.v[size_t(c.worst) * nc + k]); std::printf("\n"); }
        rows.push_back({st, name, c.rel, c.maxRelElem, tol, c.rel <= tol});
    };
    // boundary (SoA nc blocks of nB) per patch
    auto cmpPatches = [&](const std::string& st, const std::string& name, const std::vector<double>& bsoa, int nc, double tol, const char* infix = ".b.") {
        for (auto& p : hm.patches) {
            std::string n = name + infix + p.name; if (!D.has(n)) continue;
            std::vector<double> o(size_t(p.size) * nc);
            for (int k = 0; k < nc; ++k) for (int i = 0; i < p.size; ++i) o[size_t(k) * p.size + i] = bsoa[size_t(k) * nB + p.bstart + i];
            DumpArray R = D.get(n); Cmp c = compareSoA(o, R, p.size, nc);
            if (c.rel > tol && c.worst >= 0) { std::printf("  worst %s[%ld]: gf", n.c_str(), c.worst); for (int k = 0; k < nc; ++k) std::printf(" %.9g", o[size_t(k) * p.size + c.worst]); std::printf(" | of"); for (int k = 0; k < nc; ++k) std::printf(" %.9g", R.v[size_t(c.worst) * nc + k]); std::printf("\n"); }
            rows.push_back({st, n, c.rel, c.maxRelElem, tol, c.rel <= tol || c.maxAbs < 1e-25});
        }
    };
    auto field = [&](const std::string& st, const std::string& name, Field& F, double tol) {
        cmpCells(st, name, F.in.download(), F.nComp, tol); cmpPatches(st, name, F.b.download(), F.nComp, tol);
    };
    auto cells = [&](const std::string& st, const std::string& name, const DArray<double>& a, int nc, double tol) {
        auto h = a.download(); h.resize(size_t(nc) * nC); cmpCells(st, name, h, nc, tol);
    };
    auto surface = [&](const std::string& st, const std::string& name, const DArray<double>& a, double tol) {
        auto h = a.download();
        std::vector<double> in(h.begin(), h.begin() + nI), b(h.begin() + nI, h.begin() + nI + nB);
        if (D.has(name)) { Cmp c = compareSoA(in, D.get(name), nI, 1); rows.push_back({st, name, c.rel, c.maxRelElem, tol, c.rel <= tol}); }
        cmpPatches(st, name, b, 1, tol);
    };
    auto matrix = [&](const std::string& st, const std::string& name, Matrix& M, double tol) {
        auto dg = M.diag.download(), up = M.upper.download(), lo = M.asym ? M.lower.download() : up;
        cmpCells(st, name + ".diag", dg, 1, tol);
        if (D.has(name + ".upper")) { auto R = D.get(name + ".upper"); Cmp c = compareSoA(up, R, nI, 1); if (c.rel > tol) std::printf("  worst %s.upper[%ld]: gf %.12g of %.12g\n", name.c_str(), c.worst, up[c.worst], R.v[c.worst]); rows.push_back({st, name + ".upper", c.rel, c.maxRelElem, tol, c.rel <= tol}); }
        if (D.has(name + ".lower")) { Cmp c = compareSoA(lo, D.get(name + ".lower"), nI, 1); rows.push_back({st, name + ".lower", c.rel, c.maxRelElem, tol, c.rel <= tol}); }
        cmpCells(st, name + ".source", M.source.download(), M.nComp, tol);
        cmpPatches(st, name, M.ic.download(), M.nComp, tol, ".ic."); cmpPatches(st, name, M.bc.download(), M.nComp, tol, ".bc.");
    };
    // assembled quantities: bit-level agreement expected up to summation order (1e-10);
    // solved quantities: limited by the reference linear-solver tolerance (1e-15 abs, iterative) -> 1e-7
    const double tA = 1e-10, tS = 1e-7;
    S.hook = [&](const std::string& st) {
        if (st == "S.U_mrfbc") field(st, st, S.U, tA);
        else if (st == "S.gradU") { cells(st, st, S.gradU, 9, tA); cmpPatches(st, st, S.gradUb.download(), 9, tA); }
        else if (st == "S.UEqn_raw" || st == "S.UEqn") matrix(st, st, S.MU, tA);
        else if (st == "S.UEqn_gp") matrix(st, st, S.MU2, tA);
        else if (st == "S.U_pred") field(st, st, S.U, tS);
        else if (st == "S.H") { cells(st, "S.rAU", S.rAU, 1, tS); cells(st, st, S.Hcell, 3, tS); }
        else if (st == "S.HbyA") { cells(st, st, S.HbyA, 3, tS); cmpPatches(st, st, S.HbyAb.download(), 3, tS); }
        else if (st == "S.phiHbyA_abs" || st == "S.phiHbyA") surface(st, st, S.phiHbyA, tS);
        else if (st == "S.p_bc") field(st, st, S.p, tS);
        else if (st.rfind("S.pEqn", 0) == 0) matrix(st, st, S.Mp, tS);
        else if (st == "S.p0" || st == "S.p1" || st == "S.p2" || st == "S.p_relaxed") field(st, st, S.p, tS);
        else if (st == "S.phi") surface(st, st, S.phi, tS);
        else if (st == "S.U") field(st, st, S.U, tS);
        else if (st == "T.divU") {
            // divU is the continuity residual of the p solve: compare V*divU against the cell flux throughput sum|phi|
            auto mine = S.divU.download(); auto R = D.get(st); auto ph = S.phi.download();
            std::vector<double> thr(nC, 0.0);
            for (int f = 0; f < hm.nFaces; ++f) { thr[hm.owner[f]] += std::fabs(ph[f]); if (f < nI) thr[hm.neighbour[f]] += std::fabs(ph[f]); }
            double worst = 0; for (int c = 0; c < nC; ++c) worst = std::fmax(worst, std::fabs(mine[c] - R.v[c]) * hm.V[c] / (thr[c] + 1e-300));
            rows.push_back({st, "T.divU (V*|d|/sum|phi|)", worst, worst, 1e-5, worst <= 1e-5});  // per-cell: tiny near-wall cells magnify 1e-9 flux noise
        }
        else if (st == "T.G_pre") { cells(st, "T.gradU", S.tGradU, 9, tS); cells(st, st, S.G, 1, tS); }
        else if (st == "T.G") { cells(st, st, S.G, 1, tS); cells(st, "T.omega_wf", S.omega.in, 1, tS); }
        else if (st == "T.F1") { cells(st, "T.CDkOmega", S.CDk, 1, tS); cells(st, "T.F1", S.F1, 1, tS); cells(st, "T.F23", S.F23, 1, tS); }
        else if (st == "T.GbyNu") cells(st, st, S.GbyNu0, 1, tS);
        else if (st == "T.omegaEqn_raw" || st == "T.omegaEqn") matrix(st, st, S.Momega, tS);
        else if (st == "T.omega_solved" || st == "T.omega") field(st, st, S.omega, tS);
        else if (st == "T.kEqn_raw" || st == "T.kEqn") matrix(st, st, S.Mk, tS);
        else if (st == "T.k_solved" || st == "T.k") field(st, st, S.k, tS);
        else if (st == "T.nut") field(st, st, S.nut, 1e-6);  // nut amplifies omega solver-tolerance noise via F2
        else if (st == "G.dVdy") { cells(st, "G.S", S.gS, 1, tS); cells(st, "G.Omega", S.gVort, 1, tS); cells(st, st, S.gdVdy, 1, tS); }
        else if (st == "G.gammaEqn_raw" || st == "G.gammaEqn") matrix(st, st, S.Mgam, tS);
        else if (st == "G.gamma_solved" || st == "G.gammaInt") field(st, st, S.gam, 1e-6);  // end of the solved chain: p-solver noise (DIC vs Jacobi, both 1e-15) propagates via U, phi
        else if (st == "G.Pklim") cells(st, st, S.Pklim, 1, tS);
    };
    { auto h = S.hook; S.hook = nullptr; for (int n = 1; n < nRun; ++n) S.iterate(); S.hook = h; }
    S.iterate();
    int fails = 0; std::string last;
    for (auto& r : rows) {
        if (r.stage != last) { std::printf("%s\n", r.stage.c_str()); last = r.stage; }
        if (!r.ok) ++fails;
        std::printf("  %-36s rel=%9.2e elem=%9.2e tol=%.0e %s\n", r.name.c_str(), r.rel, r.relElem, r.tol, r.ok ? "PASS" : "FAIL");
    }
    for (auto& [n, p] : S.perf.first) std::printf("solver %-9s init %.3e final %.3e iters %d\n", n.c_str(), p.init, p.fin, p.iters);
    std::printf("%s: %d of %zu comparisons failed\n", fails ? "FAILED" : "ALL PASSED", fails, rows.size());
    return fails ? 1 : 0;
}
