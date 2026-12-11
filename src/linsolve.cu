// linsolve.cu: see linsolve.cuh
#include "linsolve.cuh"

#include <cmath>

namespace gf {

__global__ void kSpmv(DM m, const double* d, const double* val, const double* x, double* yv)
{
    FOR_N(c, m.nC);
    double s = d[c] * x[c];
    for (int k = m.rowStart[c]; k < m.rowStart[c + 1]; ++k) s += val[k] * x[m.colIdx[k]];
    yv[c] = s;
}
__global__ void kSumA(DM m, const double* d, const double* val, double* s)
{
    FOR_N(c, m.nC);
    double a = d[c];
    for (int k = m.rowStart[c]; k < m.rowStart[c + 1]; ++k) a += val[k];
    s[c] = a;
}

LinearSolver::LinearSolver(const DM& mm) : m(mm)
{
    for (auto* a : {&r, &r0, &pv, &v, &s, &t, &z, &y, &tmp}) a->alloc(m.nC);
}

__device__ inline double rowAx(const DM& m, const double* d, const double* val, const double* x, long c)
{
    double s = d[c] * x[c];
    for (int k = m.rowStart[c]; k < m.rowStart[c + 1]; ++k) s += val[k] * x[m.colIdx[k]];
    return s;
}

// OpenFOAM lduMatrix::solver::normFactor with Ax given; also returns sum|b - Ax| and leaves r = b - Ax.
// 2 host syncs (gAverage(psi), then the fused sums).
static void initResidual(const DM& m, const double* d, const double* val, const double* b, const double* x, double* Ax, double* r, double& nf, double& res)
{
    const int n = m.nC; DM mm = m;
    const double xRef = sum1(n, [x] __device__(long i) { return x[i]; }) / n;
    double s[2];
    forEachSum<2>(n, [=] __device__(long i, double* a) {
        const double ax = rowAx(mm, d, val, x, i);
        double sA = d[i]; for (int k = mm.rowStart[i]; k < mm.rowStart[i + 1]; ++k) sA += val[k];
        const double t = sA * xRef;
        Ax[i] = ax; r[i] = b[i] - ax;
        a[0] += fabs(ax - t) + fabs(b[i] - t);
        a[1] += fabs(b[i] - ax);
    }, s);
    nf = s[0] + 1e-20; res = s[1] / nf;
}

double LinearSolver::normFactor(const double* d, const double* val, const double* b, const double* x, const double*)
{
    double nf, res; initResidual(m, d, val, b, x, y, r, nf, res); return nf;
}

double LinearSolver::residual(const double* d, const double* val, const double* b, const double* x, double& nf)
{
    double res; initResidual(m, d, val, b, x, y, tmp, nf, res); return res;
}

static inline bool converged(double fin, double init, const SolverCtl& c)
{
    return fin < c.tol || (c.relTol > 1e-20 && fin < c.relTol * init);
}

// PCG (Jacobi or external preconditioner) and right-Jacobi BiCGStab, OpenFOAM normalisation and convergence test.
Perf LinearSolver::solve(const double* d, const double* val, const double* b, double* x, bool symmetric, const SolverCtl& ctl)
{
    const int n = m.nC; DM mm = m;
    Perf P;
    double nf;
    double *rr = r, *pp = pv, *zz = z, *q = v;
    initResidual(m, d, val, b, x, y, rr, nf, P.init);
    P.fin = P.init;
    auto more = [&]() { return (P.iters < ctl.maxIter && !converged(P.fin, P.init, ctl)) || P.iters < ctl.minIter; };
    if (!more()) return P;

    if (symmetric) {
        // rho = z.r with z = M r
        double rho;
        if (prec) { prec(rr, zz); rho = sum1(n, [=] __device__(long i) { return zz[i] * rr[i]; }); }
        else rho = sum1(n, [=] __device__(long i) { const double zi = rr[i] / d[i]; zz[i] = zi; return zi * rr[i]; });
        double rhoOld = 0.0;
        do {
            if (P.iters == 0) forEach(n, [=] __device__(long i) { pp[i] = zz[i]; });
            else { const double beta = rho / rhoOld; forEach(n, [=] __device__(long i) { pp[i] = zz[i] + beta * pp[i]; }); }
            const double pq = sum1(n, [=] __device__(long i) { const double qi = rowAx(mm, d, val, pp, i); q[i] = qi; return pp[i] * qi; });
            if (std::fabs(pq) < 1e-300) break;
            const double alpha = rho / pq;
            ++P.iters;
            rhoOld = rho;
            double s[2];
            if (prec) {
                forEach(n, [=] __device__(long i) { x[i] += alpha * pp[i]; rr[i] -= alpha * q[i]; });
                prec(rr, zz);  // speculative: also used for the next rho (wasted only on the last iteration)
                forEachSum<2>(n, [=] __device__(long i, double* a) { a[0] += fabs(rr[i]); a[1] += zz[i] * rr[i]; }, s);
            } else {
                forEachSum<2>(n, [=] __device__(long i, double* a) {
                    x[i] += alpha * pp[i]; const double ri = rr[i] - alpha * q[i]; rr[i] = ri;
                    const double zi = ri / d[i]; zz[i] = zi; a[0] += fabs(ri); a[1] += zi * ri;
                }, s);
            }
            P.fin = s[0] / nf; rho = s[1];
        } while (more());
        return P;
    }
    // BiCGStab (van der Vorst) with right Jacobi preconditioning
    double *r0p = r0, *vv = v, *ss = s, *tt = t, *yy = y, *zp = z;
    forEach(n, [=] __device__(long i) { r0p[i] = rr[i]; pp[i] = 0; vv[i] = 0; });
    double rho = sum1(n, [=] __device__(long i) { return rr[i] * rr[i]; });
    double rhoOld = 1, alpha = 1, omega = 1;
    do {
        if (std::fabs(rho) < 1e-300) break;
        const double beta = (rho / rhoOld) * (alpha / omega);
        forEach(n, [=] __device__(long i) { const double pi = rr[i] + beta * (pp[i] - omega * vv[i]); pp[i] = pi; yy[i] = pi / d[i]; });
        const double r0v = sum1(n, [=] __device__(long i) { const double vi = rowAx(mm, d, val, yy, i); vv[i] = vi; return r0p[i] * vi; });
        if (std::fabs(r0v) < 1e-300) break;
        alpha = rho / r0v;
        forEach(n, [=] __device__(long i) { const double si = rr[i] - alpha * vv[i]; ss[i] = si; zp[i] = si / d[i]; });
        ++P.iters;
        double a3[3];  // t = A z ; sums: t.t, t.s, |s|
        forEachSum<3>(n, [=] __device__(long i, double* a) { const double ti = rowAx(mm, d, val, zp, i); tt[i] = ti; a[0] += ti * ti; a[1] += ti * ss[i]; a[2] += fabs(ss[i]); }, a3);
        const double sres = a3[2] / nf;
        if ((sres < ctl.tol || (ctl.relTol > 1e-20 && sres < ctl.relTol * P.init)) && P.iters >= ctl.minIter) {
            forEach(n, [=] __device__(long i) { x[i] += alpha * yy[i]; rr[i] = ss[i]; });
            P.fin = sres; return P;
        }
        omega = a3[0] > 0 ? a3[1] / a3[0] : 0.0;
        double a2[2];
        const double om = omega;
        forEachSum<2>(n, [=] __device__(long i, double* a) {
            x[i] += alpha * yy[i] + om * zp[i]; const double ri = ss[i] - om * tt[i]; rr[i] = ri;
            a[0] += fabs(ri); a[1] += r0p[i] * ri;
        }, a2);
        P.fin = a2[0] / nf; rhoOld = rho; rho = a2[1];
        if (omega == 0.0) break;
    } while (more());
    return P;
}

} // namespace gf
