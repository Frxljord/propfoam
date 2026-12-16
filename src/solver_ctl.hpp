// solver_ctl.hpp: per-field numerics selected by the case dictionaries.
#pragma once
#include "vec.hpp"

#include <string>

namespace gf {

// linear solver controls (lduMatrix::solver::readControls + solver-specific entries)
struct SolverCtl {
    std::string name = "smoothSolver";       // smoothSolver | GAMG | PCG | PBiCGStab
    std::string smoother = "symGaussSeidel"; // smoothSolver / GAMG
    std::string preconditioner = "DIC";      // PCG
    double tol = 1e-6, relTol = 0;
    int maxIter = 1000, minIter = 0, nSweeps = 1;
    // GAMG
    int nCellsInCoarsestLevel = 10, mergeLevels = 1, nPreSweeps = 0, nPostSweeps = 2, postSweepsLevelMultiplier = 1,
        maxPostSweeps = 4, nFinestSweeps = 2;
    bool cacheAgglomeration = true, interpolateCorrection = false, scaleCorrection = true, directSolveCoarsest = false;
    std::string agglomerator = "faceAreaPair";
    int chebyDegree = 3;              // polynomial degree per smoothing sweep
    double chebyRatio = 20;           // target interval [lambdaMax/ratio, lambdaMax]
    bool cycleCG = false;             // 32/16-bit cycle: precondition flexible conjugate gradients with it instead of iterating it
    int cgPrecision = 64;             // with cycleCG: bits of its vectors. 32: on the correction, from an FP64 residual; needs relTol >= 1e-3 and OFSolvers::coefsFitFloat, else 64
    bool cycleGuess = false;          // with cycleCG: start from the correction made by the same solve of the previous time step (OFSolvers::guess)
    int cyclePrecision = 64;          // Chebyshev GAMG: bits of the V-cycle's matrix coefficients (64, or 32 / 16 with FP32 vectors)
    int sweepPrecision = 32;          // smoothSolver after FP32 assembly: bits of the sweeps
};
// bits used to assemble each equation (src/fast.cu); pressureMatrix: coefficients stored for the pressure solver's residual
struct AssemblyPrecision {
    int momentum = 64, pressure = 64, pressureMatrix = 64, turbulence = 64;
    bool any32() const { return momentum == 32 || pressure == 32 || turbulence == 32; }
};
// solver performance: initial and final normalised residual, iterations
struct Perf { double init = 0, fin = 0; int iters = 0; };

constexpr double SOLVER_SMALL = 1e-20;    // solverPerformance::small_
// SolverPerformance::checkConvergence
GF_HD inline bool converged(double fin, double init, double tol, double relTol)
{
    return fin < tol || (relTol > SOLVER_SMALL && fin < relTol * init);
}

// gradient scheme: base 0 = Gauss linear, 1 = leastSquares; limited = cellLimited <base> 1
struct GradSpec { int base = 0; bool limited = false; };

} // namespace gf
