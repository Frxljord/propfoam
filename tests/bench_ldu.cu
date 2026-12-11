// bench_ldu: timing of the exact LDU kernels (wavefront GS / DIC, residual) on a case mesh.
// usage: bench_ldu CASE [reps]
#include "../src/ldu.cuh"
#include "../src/mesh.hpp"
#include <cstdio>
using namespace gf;

SumBuf& gf::SB() { static SumBuf b; return b; }

int main(int argc, char** argv)
{
    Mesh m; m.read(argv[1], "rotatingZone");
    const int reps = argc > 2 ? std::stoi(argv[2]) : 50;
    LduAddr a; a.build(m.nCells, std::vector<int>(m.owner.begin(), m.owner.begin() + m.nInternalFaces), m.neighbour);
    const int n = m.nCells, nF = m.nInternalFaces;
    // diagonally dominant test matrix from the mesh (Laplacian-like, asymmetric lower)
    std::vector<double> d(n, 0.0), up(nF), lo(nF), b(n, 1.0);
    for (int f = 0; f < nF; ++f) { up[f] = -m.magSf[f]; lo[f] = -1.1 * m.magSf[f]; d[m.owner[f]] += 1.2 * m.magSf[f]; d[m.neighbour[f]] += 1.2 * m.magSf[f]; }
    DArray<double> D, U, L, B, X, BP, RD, R, W;
    D.upload(d); U.upload(up); L.upload(lo); B.upload(b); X.alloc(n); X.zero(); BP.alloc(n); RD.alloc(n); R.alloc(n); W.alloc(n);
    LduView A = view(a, D, U, L), As = view(a, D, U, nullptr);
    Timer t;
    auto bench = [&](const char* name, auto fn) {
        fn(); CK(cudaDeviceSynchronize());
        t.start(); for (int r = 0; r < reps; ++r) fn(); const double s = t.stop() / reps;
        std::printf("  %-28s %8.1f us\n", name, 1e6 * s);
    };
    std::printf("n %d, forward levels %d, backward levels %d\n", n, a.nFwdLevels, a.nBwdLevels);
    bench("residual", [&] { lduResidual(A, X, B, R); });
    bench("GaussSeidel sweep", [&] { gaussSeidel(a, A, X, B, BP, 1); });
    bench("symGaussSeidel sweep", [&] { symGaussSeidel(a, A, X, B, BP, 1); });
    bench("DIC reciprocalD", [&] { dicReciprocalD(a, As, RD); });
    bench("DIC precondition", [&] { dicPrecondition(a, As, RD, B, W); });
    return 0;
}
