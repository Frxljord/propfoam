// test_gpumover CASE [deg-per-step] [positions]: the device mover against mover.cpp at positions spread over
// every stored angle. Face lists and sweep orders must be identical, geometry equal to round-off.
#include "../src/gpumover.cuh"
#include "../src/levels.hpp"
#include <cmath>
#include <cstdio>
#include <string>
using namespace gf;

int main(int argc, char** argv)
{
    if (argc < 2) { std::fprintf(stderr, "usage: test_gpumover CASE [deg-per-step] [positions]\n"); return 2; }
    const double deg = argc > 2 ? std::stod(argv[2]) : 0.1;
    const int samples = argc > 3 ? std::stoi(argv[3]) : 40;
    Mesh m; m.read(argv[1], "rotatingZone");
    SlidingMesh s; s.init(m, {0, 0, 0}, {0, 0, 1}); s.initMover(deg);
    const Mesh& b = s.base();
    GpuMover gpu(s, false);
    GpuPosition q;
    long mismatches = 0; double worstArea = 0, worstCentre = 0, worstFlux = 0;
    for (int k = 0; k < samples; ++k) {
        const int file = 1 + int((long(k) * (s.nStored() - 1)) / std::max(1, samples - 1));
        const NccPosition p = s.load(file);
        gpu.compute(file, q);
        long bad = 0;
        auto ints = [&](const DArray<int>& a, const std::vector<int>& h) {
            const auto v = a.download();
            if (v.size() != h.size()) { ++bad; return; }
            for (size_t i = 0; i < v.size(); ++i) bad += v[i] != h[i];
        };
        ints(q.cSlot, p.cSlot); ints(q.cOwn, p.cOwn); ints(q.cNei, p.cNei); ints(q.bCell, p.bCell);
        auto geo = [&](const DArray<FaceCore>& a, const std::vector<FaceGeo>& h) {
            const auto v = a.download();
            if (v.size() != h.size()) { ++bad; return; }
            for (size_t i = 0; i < v.size(); ++i) {
                const double area = std::sqrt(h[i].S[0] * h[i].S[0] + h[i].S[1] * h[i].S[1] + h[i].S[2] * h[i].S[2]);
                for (int d = 0; d < 3; ++d) {
                    worstArea = std::max(worstArea, std::fabs(v[i].S[d] - h[i].S[d]));
                    if (area > 1e-12) worstCentre = std::max(worstCentre, std::fabs(v[i].C[d] - h[i].C[d]));
                }
                worstFlux = std::max(worstFlux, std::fabs(v[i].swept - h[i].swept));
            }
        };
        geo(q.cCore, p.cGeo); geo(q.bCore, p.bGeo);
        // sweep levels as the host computes them
        const int nI = int(s.regular().size() + p.cSlot.size());
        std::vector<int> l(nI), u(nI), fl, bl, start;
        for (int f = 0, c = 0, r = 0; f < nI; ++f) {
            if (c < int(p.cSlot.size()) && p.cSlot[c] == f) { l[f] = p.cOwn[c]; u[f] = p.cNei[c]; ++c; }
            else { const int bf = s.regular()[r++]; l[f] = b.owner[bf]; u[f] = b.neighbour[bf]; }
        }
        dependencyLevels(b.nCells, l, u, fl, bl);
        ints(q.fwd, levelOrder(fl, start)); ints(q.bwd, levelOrder(bl, start));
        mismatches += bad;
        if (bad) std::printf("position %d: %ld mismatches\n", file, bad);
    }
    std::printf("%d positions: %ld integer mismatches; largest difference in area vector %.3g m2, face centre %.3g m, swept volume %.3g m3\n",
                samples, mismatches, worstArea, worstCentre, worstFlux);
    std::printf("device mover: %.2f ms per position\n", 1e3 * gpu.computeSeconds / gpu.computed);
    const bool ok = !mismatches && worstArea < 1e-12 && worstCentre < 1e-10 && worstFlux < 1e-14;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
