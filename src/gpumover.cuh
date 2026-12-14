// gpumover.cuh: one rotor position of the sliding mesh, as the device assembly (motion.cu) consumes it, and
// the device version of gpufoam's mover that computes it during the run.
#pragma once
#include "gpu.cuh"
#include "ncc.hpp"

#include <condition_variable>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace gf {

// The part of a face's geometry that cannot be recomputed. With gpufoam's own mover the weights, delta
// coefficients and correction vectors follow from this and the cell centres, on the device.
struct FaceCore { double S[3], C[3], swept; };

struct GpuPosition {
    DArray<int> cSlot, cOwn, cNei, bCell, corrSlot, fwd, bwd;
    DArray<FaceGeo> cGeo, bGeo, corrGeo;
    DArray<FaceCore> cCore, bCore;                 // instead of cGeo, bGeo
    std::vector<int> fwdStart, bwdStart;
    double uncovered = 0;
};

struct GpuMoverData;

// mover.cpp on the device: the interface geometry of any stored position and, unless the sweeps are coloured,
// the level ordering of its Gauss-Seidel sweeps. All work goes to the mover's own stream and uses buffers
// allocated up front, so it can run on a second host thread while the solver is busy.
class GpuMover {
public:
    GpuMover(const SlidingMesh& s, bool coloured);
    ~GpuMover();
    void compute(int file, GpuPosition& out);
    // size every buffer, those of the background position included, before the solver starts
    void prime(int file, GpuPosition& out);

    // background use: start(file) returns at once; take(file, out) waits for it and swaps the result into out
    void start(int file);
    void take(int file, GpuPosition& out);

    long computed = 0;
    double computeSeconds = 0, geometrySeconds = 0, orderSeconds = 0, waitSeconds = 0;

private:
    std::unique_ptr<GpuMoverData> d;
    std::thread worker;
    std::mutex mutex;
    std::condition_variable wake;
    GpuPosition ahead;                             // the position being computed in the background
    int wanted = 0, ready = 0;
    bool quit = false;
    std::exception_ptr error;
    void loop();
};

} // namespace gf
