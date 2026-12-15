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
