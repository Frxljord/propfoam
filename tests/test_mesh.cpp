// test_mesh: geometry, interpolation geometry and wall distance vs OpenFOAM (gfSimpleFoam dump, iteration 0).
#include "../src/dumpref.hpp"
#include "../src/mesh.hpp"
#include <chrono>
#include <cstdio>
using namespace gf;
static int fails = 0;
static void check(const char* what, const Cmp& c, double tol)
{
    bool ok = c.rel <= tol;
    if (!ok) ++fails;
    std::printf("  %-34s rel(max|d|/max|ref|)=%9.2e  maxRelElem=%9.2e  %s\n", what, c.rel, c.maxRelElem, ok ? "PASS" : "FAIL");
}
int main(int argc, char** argv)
{
    if (argc < 3) { std::fprintf(stderr, "usage: test_mesh CASE DUMPDIR/0\n"); return 2; }
    auto t0 = std::chrono::steady_clock::now();
    Mesh m; m.read(argv[1], "rotatingZone");
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("mesh: %d cells, %d internal faces, %d boundary faces, read+geometry+wallDist %.2f s\n", m.nCells, m.nInternalFaces, m.nBFaces(), secs);
    DumpDir D; if (!D.open(argv[2])) { std::fprintf(stderr, "no dump\n"); return 2; }
    const int nC = m.nCells, nI = m.nInternalFaces, nF = m.nFaces;
    auto internalSoA = [&](const std::vector<double>& a, int nc) { std::vector<double> o(size_t(nI) * nc); for (int k = 0; k < nc; ++k) for (int f = 0; f < nI; ++f) o[size_t(k) * nI + f] = a[size_t(k) * nF + f]; return o; };
    auto patchSoA = [&](const std::vector<double>& a, int nc, const Patch& p, bool boundaryArray) { std::vector<double> o(size_t(p.size) * nc);
        for (int k = 0; k < nc; ++k) for (int i = 0; i < p.size; ++i) o[size_t(k) * p.size + i] = boundaryArray ? a[size_t(k) * m.nBFaces() + p.bstart + i] : a[size_t(k) * nF + p.start + i]; return o; };
    auto surf = [&](const char* name, const std::vector<double>& a, int nc, double tol) {
        check((std::string(name) + " (internal)").c_str(), compareSoA(internalSoA(a, nc), D.get(name), nI, nc), tol);
        for (auto& p : m.patches) { std::string n = std::string(name) + ".b." + p.name; if (D.has(n)) check(n.c_str(), compareSoA(patchSoA(a, nc, p, false), D.get(n), p.size, nc), tol); }
    };
    std::printf("geometry\n");
    check("M.C", compareSoA(m.C, D.get("M.C"), nC, 3), 1e-14);
    check("M.V", compareSoA(m.V, D.get("M.V"), nC, 1), 1e-14);
    surf("M.Cf", m.Cf, 3, 1e-14); surf("M.Sf", m.Sf, 3, 1e-14); surf("M.magSf", m.magSf, 1, 1e-14);
    std::printf("interpolation geometry\n");
    surf("M.weights", m.weights, 1, 1e-13); surf("M.deltaCoeffs", m.deltaCoeffs, 1, 1e-13);
    surf("M.nonOrthDeltaCoeffs", m.nonOrthDeltaCoeffs, 1, 1e-13);
    check("M.nonOrthCorrectionVectors", compareSoA(internalSoA(m.corrVec, 3), D.get("M.nonOrthCorrectionVectors"), nI, 3), 1e-11);
    std::printf("wall distance (meshWave emulation; OpenFOAM's wave can miss the true nearest centre)\n");
    Cmp cy = compareSoA(m.y, D.get("M.y"), nC, 1);
    check("M.y (cells)", cy, 1e-3);
    { auto r = D.get("M.y"); long nDiff = 0; double worstNear = 0; for (int c = 0; c < nC; ++c) { double d = std::fabs(m.y[c] - r.v[c]) / r.v[c]; if (d > 1e-9) { ++nDiff; } if (r.v[c] < 2e-3) worstNear = std::fmax(worstNear, d); }
      std::printf("  cells differing by >1e-9 rel: %ld of %d; worst rel diff for y<2mm: %.2e\n", nDiff, nC, worstNear); if (worstNear > 1e-8) ++fails; }
    for (auto& p : m.patches) { std::string n = "M.y.b." + p.name; if (D.has(n)) check(n.c_str(), compareSoA(patchSoA(m.yB, 1, p, true), D.get(n), p.size, 1), 1e-3); }
    std::printf("%s (%d failures)\n", fails ? "FAILED" : "ALL PASSED", fails);
    return fails ? 1 : 0;
}
