// linsolve.cuh: Krylov solvers on the cell-CSR form of an lduMatrix component, with OpenFOAM's
// residual definition (lduMatrix::solver::normFactor, L1 scaled) and convergence test
// (SolverPerformance::checkConvergence).
#pragma once
#include "fvcore.cuh"
#include "ldu.cuh"

#include <functional>
#include <string>

namespace gf {


// A = diag + offdiag(CSR: rowStart/colIdx from DM, values val)
struct SysView {
    const DM* m; const double *d, *val;
};

__global__ void kSpmv(DM m, const double* d, const double* val, const double* x, double* y);
__global__ void kSumA(DM m, const double* d, const double* val, double* s);

class LinearSolver {
public:
    explicit LinearSolver(const DM& m);
    // solve (d + offdiag) x = b. Returns OpenFOAM-normalised residuals.
    Perf solve(const double* d, const double* val, const double* b, double* x, bool symmetric, const SolverCtl& ctl);
    // residual only (for reporting / tests)
    double residual(const double* d, const double* val, const double* b, const double* x, double& normFactor);
    const DM& m;
    std::function<void(const double* r, double* z)> prec;  // optional symmetric preconditioner for PCG (else Jacobi)
    DArray<double> r, r0, pv, v, s, t, z, y, tmp;
public:
    double normFactor(const double* d, const double* val, const double* b, const double* x, const double* Ax);
};

} // namespace gf
