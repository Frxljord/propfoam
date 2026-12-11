// Compare tightly converged GAMG solutions of identical OpenFOAM pressure systems.
#include "../src/simple.cuh"
#include "../src/dumpref.hpp"
#include <cstdio>
#include <cmath>
using namespace gf;

int main(int argc, char** argv)
{
    if (argc < 3) { std::fprintf(stderr, "usage: test_pressure_chebyshev CASE ITER...\n"); return 2; }
    const std::string cs = argv[1];
    Mesh mesh; mesh.read(cs, "rotatingZone");
    const auto cfg = readCaseConfig(cs);
    constexpr double targetTol = 1e-13;
    int fails = 0;
    for (int arg = 2; arg < argc; ++arg) {
        DumpDir dump;
        if (!dump.open(cs + "/dump/" + argv[arg])) return 2;
        const std::string matrix = "S.pEqn0";
        auto d = dump.get(matrix + ".diag").v, b = dump.get(matrix + ".source").v;
        auto up = dump.get(matrix + ".upper").v, x0 = dump.get("S.p_bc").v;
        if (d.size() != size_t(mesh.nCells) || b.size() != d.size() || x0.size() != d.size()) return 2;
        for (auto& patch : mesh.patches) {
            auto ic = dump.get(matrix + ".ic." + patch.name).v, bc = dump.get(matrix + ".bc." + patch.name).v;
            if (ic.size() != size_t(patch.size) || bc.size() != ic.size()) return 2;
            for (int j = 0; j < patch.size; ++j) { const int c = mesh.owner[patch.start + j]; d[c] += ic[j]; b[c] += bc[j]; }
        }
        std::vector<double> results[2]; Perf perf[2];
        for (int variant = 0; variant < 2; ++variant) {
            OFSolvers solver(mesh);
            SolverCtl ctl = cfg.solP;
            ctl.tol = targetTol; ctl.relTol = 0; ctl.maxIter = 2000;
            if (variant) { ctl.smoother = "Chebyshev"; ctl.chebyDegree = 3; ctl.chebyRatio = 10; }
            DArray<double> D, U, B, X;
            D.upload(d); U.upload(up); B.upload(b); X.upload(x0);
            perf[variant] = solver.solve(D, U, nullptr, B, X, ctl);
            results[variant] = X.download();
        }
        double diff2 = 0, ref2 = 0;
        for (size_t i = 0; i < d.size(); ++i) {
            const double e = results[1][i] - results[0][i];
            diff2 += e * e; ref2 += results[0][i] * results[0][i];
        }
        const double rel = std::sqrt(diff2 / ref2);
        const bool ok = perf[0].fin < targetTol && perf[1].fin < targetTol && std::isfinite(rel) && rel < 1e-6;
        fails += !ok;
        std::printf("iteration %s: DIC cycles %d residual %.3e | Chebyshev cycles %d residual %.3e | solution relative L2 %.3e %s\n",
                    argv[arg], perf[0].iters, perf[0].fin, perf[1].iters, perf[1].fin, rel, ok ? "PASS" : "FAIL");
        std::fflush(stdout);
    }
    return fails ? 1 : 0;
}
