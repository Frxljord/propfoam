// test_solvers: OpenFOAM linear solvers on the GPU vs the serial OpenFOAM run, solve by solve.
// For each dumped iteration, every linear solve (Ux, Uy, Uz, p x (nNonOrth+1), omega, k, gammaInt) is
// re-run from OpenFOAM's own matrix and initial field; the solution is compared element by element and
// the initial/final residuals and iteration counts are compared with OpenFOAM's log.
// usage: test_solvers CASE ITER...   (CASE = serial run with gfSimpleFoam dumps in CASE/dump/<iter>)
#include "../src/dumpref.hpp"
#include "../src/simple.cuh"

#include <cstdio>
#include <fstream>
#include <regex>
using namespace gf;

struct LogSolve { std::string field; double init, fin; int iters; };

static std::map<int, std::vector<LogSolve>> readLog(const std::string& path)
{
    std::map<int, std::vector<LogSolve>> out; std::ifstream f(path); std::string line; int it = 0;
    std::regex t("^Time = (\\d+)"), s("Solving for (\\w+), Initial residual = ([-0-9.e+]+), Final residual = ([-0-9.e+]+), No Iterations (\\d+)");
    std::smatch mt;
    while (std::getline(f, line)) {
        if (std::regex_search(line, mt, t)) it = std::stoi(mt[1]);
        else if (std::regex_search(line, mt, s)) out[it].push_back({mt[1], std::stod(mt[2]), std::stod(mt[3]), std::stoi(mt[4])});
    }
    return out;
}

int main(int argc, char** argv)
{
    if (argc < 3) { std::fprintf(stderr, "usage: test_solvers CASE ITER...\n"); return 2; }
    const std::string cs = argv[1];
    Mesh hm; hm.read(cs, "rotatingZone");
    CaseConfig cfg = readCaseConfig(cs);
    OFSolvers S(hm);
    S.coloured = getenv("GF_COLOURED") != nullptr;
    const int nC = hm.nCells, nI = hm.nInternalFaces, nB = hm.nBFaces();
    auto log = readLog(cs + "/log.simpleFoam");
    int fails = 0, nSolves = 0, nItersMatch = 0;
    double worstAll = 0;
    int gamgSolvesDone = 0;

    for (int a = 2; a < argc; ++a) {
        const int it = std::stoi(argv[a]);
        DumpDir D; if (!D.open(cs + "/dump/" + std::to_string(it))) { std::fprintf(stderr, "no dump %d\n", it); return 2; }
        // GAMG agglomeration direction: forward_ toggles across every (re)agglomeration since program start
        const int nP = cfg.nNonOrth + 1;
        for (; gamgSolvesDone < (it - 1) * nP; ++gamgSolvesDone) S.skipGamgSolve(cfg.solP);
        std::vector<LogSolve> ofl = log[it]; size_t li = 0;
        std::printf("iteration %d\n", it);

        // matrix + boundary coefficients of component c -> (d, b) as fvMatrix::solveSegregated
        auto system = [&](const std::string& M, int c, int nc, std::vector<double>& d, std::vector<double>& b) {
            auto dg = D.get(M + ".diag").v, src = D.get(M + ".source").v;
            d = dg; b.resize(nC); for (int i = 0; i < nC; ++i) b[i] = src[size_t(i) * nc + c];
            for (auto& p : hm.patches) {
                auto ic = D.get(M + ".ic." + p.name).v, bc = D.get(M + ".bc." + p.name).v;
                for (int i = 0; i < p.size; ++i) { const int cell = hm.owner[p.start + i]; d[cell] += ic[size_t(i) * nc + c]; b[cell] += bc[size_t(i) * nc + c]; }
            }
        };
        auto run = [&](const std::string& label, const std::string& M, int c, int nc, const std::string& x0Name, const std::string& refName,
                       const SolverCtl& ctl, bool sym) {
            std::vector<double> d, b; system(M, c, nc, d, b);
            auto x0 = D.get(x0Name).v, ref = D.get(refName).v;
            std::vector<double> x(nC); for (int i = 0; i < nC; ++i) x[i] = x0[size_t(i) * nc + c];
            DArray<double> dd, bb, xx, up, lo; dd.upload(d); bb.upload(b); xx.upload(x); up.upload(D.get(M + ".upper").v);
            if (!sym) lo.upload(D.get(M + ".lower").v);
            CK(cudaDeviceSynchronize()); Timer tm; tm.start();
            Perf P = S.solve(dd, up, sym ? nullptr : lo.p, bb, xx, ctl);
            const double ms = 1e3 * tm.stop();
            auto r = xx.download();
            double md = 0, mr = 0; long nEq = 0;
            for (int i = 0; i < nC; ++i) { const double v = ref[size_t(i) * nc + c]; md = std::max(md, std::fabs(r[i] - v)); mr = std::max(mr, std::fabs(v)); nEq += r[i] == v; }
            const double rel = md / mr;
            const LogSolve L = li < ofl.size() ? ofl[li++] : LogSolve{"?", 0, 0, -1};
            const bool itOk = L.iters == P.iters;
            const bool ok = rel < 1e-12 && itOk;
            fails += !ok; ++nSolves; nItersMatch += itOk; worstAll = std::max(worstAll, rel);
            std::printf("  %-9s %-13s iters gpu %3d of %3d | init gpu %.6e of %.6e | final gpu %.6e of %.6e | x rel %.2e, bitwise-equal %5.1f%% %7.2f ms %s\n",
                        label.c_str(), ctl.name.c_str(), P.iters, L.iters, P.init, L.init, P.fin, L.fin, rel, 100.0 * nEq / nC, ms, ok ? "PASS" : "FAIL");
        };
        const char* Uc[3] = {"Ux", "Uy", "Uz"};
        for (int c = 0; c < 3; ++c) run(Uc[c], "S.UEqn_gp", c, 3, "S.U_mrfbc", "S.U_pred", cfg.solU, false);
        for (int k = 0; k < nP; ++k) {
            run("p" + std::to_string(k), "S.pEqn" + std::to_string(k), 0, 1, k == 0 ? "S.p_bc" : "S.p" + std::to_string(k - 1), "S.p" + std::to_string(k), cfg.solP, true);
            ++gamgSolvesDone;
        }
        run("omega", "T.omegaEqn", 0, 1, "T.omega_wf", "T.omega_solved", cfg.solOmega, false);
        run("k", "T.kEqn", 0, 1, "T.k0", "T.k_solved", cfg.solK, false);
        run("gammaInt", "G.gammaEqn", 0, 1, "T.gammaInt0", "G.gamma_solved", cfg.solGamma, false);
    }
    (void)nI; (void)nB;
    std::printf("GAMG levels (forward start):"); for (int s : S.gamgLevelSizes(true)) std::printf(" %d", s); std::printf("\n");
    std::printf("%s: %d of %d solves failed | iteration counts equal in %d/%d | worst solution rel diff %.2e\n",
                fails ? "FAILED" : "ALL PASSED", fails, nSolves, nItersMatch, nSolves, worstAll);
    return fails ? 1 : 0;
}
