// linsolve.cuh: Krylov solvers on the cell-CSR form of an lduMatrix component, with OpenFOAM's
// residual definition (lduMatrix::solver::normFactor, L1 scaled) and convergence test
// (SolverPerformance::checkConvergence).
#pragma once
#include "fvcore.cuh"
#include "ldu.cuh"

#include <string>

namespace gf {


class LinearSolver {
public:
    explicit LinearSolver(const DM& m);
    // solve (d + offdiag) x = b. Returns OpenFOAM-normalised residuals.
    Perf solve(const double* d, const double* val, const double* b, double* x, bool symmetric, const SolverCtl& ctl);
    const DM& m;
    DArray<double> r, r0, pv, v, s, t, z, y;
};

} // namespace gf
