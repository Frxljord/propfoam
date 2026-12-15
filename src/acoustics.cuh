// In-situ Farassat 1A (impermeable surface) on wall patches, accumulated on the GPU by f1a.cu.
// The source motion follows the case:
//   moving mesh   every N time steps the face positions, normals and areas are read from the current mesh,
//                 with velocity omega x r and acceleration omega x (omega x r) at those positions.
//   steady MRF    the mesh does not move, so the rotation is applied to the sources: after the solve the final
//                 blade pressure is turned at the MRF rate and sampled at the acoustic frequency.
//   transient MRF as steady MRF, but sampling the pressure every N time steps.
//   no rotation   (transient only) fixed-surface formulation.
// Propagation delay is the physical r/c (reference solver: response_delay_s=None).
#pragma once
#include "f1a.h"
#include "simple.cuh"

#include <fstream>

namespace gf {

struct AcousticOptions {
    double frequency = 0;                        // sampling frequency [Hz]; 0: acoustics off
    std::vector<std::array<double, 3>> observers;
    std::vector<std::string> patches;            // radiating wall patches; empty: the force patch
    double soundSpeed = 343.0;
    double revolutions = 4;                      // steady MRF: length of the recorded observer signal
    bool bdf2 = false;                           // reference solver: adjust_time_step=False
    int writeEvery = 50;                         // transient: append finished samples to acoustics.csv this often
    bool dump = false;                           // also write the sampled surface data (for offline comparison)
    int vtk = -1;                                // ParaView time series in OUT/acoustics_paraview: -1 default (steady MRF only), 0 off, 1 on
};

// Construct before the first iteration (after enableMotion), call step() after every Simple::iterate()
// and finish() after the last one.
class Acoustics {
public:
    enum class Mode { MovingMesh, SteadyMRF, TransientMRF, Static };
    Acoustics(Simple& s, const AcousticOptions& opt, long totalSteps, const std::string& outDir);
    ~Acoustics();
    Acoustics(const Acoustics&) = delete;
    Acoustics& operator=(const Acoustics&) = delete;
    void step();
    void finish();
    Mode mode = Mode::Static;
    int stride = 1;          // transient: time steps per acoustic sample
    int samples = 0;         // source samples accumulated
    double seconds = 0;      // wall time spent in acoustics

public:  // (extended __device__ lambdas require public enclosing functions)
    void captureStart();
    void gather(double elapsed);

private:
    void create(const std::vector<double>& t);
    void push(int count);
    void flush(int end);
    void writeLevels();      // OUT/acoustics_levels.csv/.vtp (+ the .pvd of the time series)
    double levelDb(int component, int o) const;     // append observer samples below `end` to acoustics.csv and free them on the GPU
    double farthest() const; // upper bound of the source-observer distance over the run

    Simple& S;
    AcousticOptions opt;
    std::string out;
    long steps = 0, planned = 0;
    int flushed = 0, firstRow = 0, interval = 1, window = 0;
    std::ofstream csv;
    // Overall levels from the fluctuating pressure: running sums per observer and component (thickness, loading, total)
    std::vector<double> sum1, sum2; long rows = 0;
    bool vtk = false;
    std::vector<std::pair<double, std::string>> series;   // ParaView time series entries
    int faces = 0, imageFrom = 0;                      // half domain: acoustic faces from here on are rotated copies
    double omegaMag = 0;
    std::vector<double> times;
    DArray<int> bface, bperm;                          // boundary-face index per acoustic face; relabelling
    DArray<double> center0, normal0, area0;            // geometry at the start (3 per face, interleaved)
    DArray<double> pressure, center, normal, area, velocity, acceleration;   // current sample(s)
    DArray<int> bad;
    F1AState* f1a = nullptr;
    std::ofstream dumpP, dumpG;
};

} // namespace gf
