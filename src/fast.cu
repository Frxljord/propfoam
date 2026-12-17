// fast.cu: the iteration of momentum.cu / turbulence.cu with mixed-precision assembly, equation by equation as chosen in
// Simple::prec (the settings file of gfrun -fastest). Not for IDDES. Moving meshes: with GPU mesh motion.
//
// Same equations, schemes, boundary conditions and linear solvers; not the same last digits. Fields, fluxes, matrix
// diagonals, right-hand sides and the residual every solve starts from stay FP64. Off-diagonal coefficients are FP32, with the diagonal formed
// from the rounded values. Differences of fields are taken in FP64 and then carried in FP32: gradients,
// non-orthogonal and upwind corrections, the explicit stress and the turbulence source terms, where FP32 rounding is
// relative to the term itself. Geometry used by these terms is stored in FP32, and passes over the same faces or cells
// are merged. (GPUs without fast FP64 spend most of the exact assembly in FP64 arithmetic, not in memory traffic.)
#include "simple.cuh"
#include "fast.cuh"
#include "fvops.cuh"

#include <cmath>
#include <thrust/execution_policy.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sort.h>

namespace gf {

// ===================================================================== set-up
bool Simple::enableFast(const AssemblyPrecision& p_)
{
    prec = p_;
    if (cfg.iddes || cfg.salsa || (cfg.moving && !gpuMotionPossible())) return false;
    auto F = std::make_shared<FastData>();
    DM mm = m; const int nC = m.nC, nB = m.nB, nI = m.nI;
    for (auto* a : {&F->gU}) a->alloc(9 * size_t(nC));
    for (auto* a : {&F->gP, &F->g1, &F->gO, &F->nw}) a->alloc(3 * size_t(nC));
    for (auto* a : {&F->gUb}) a->alloc(9 * size_t(nB));
    for (auto* a : {&F->gPb, &F->g1b, &F->gOb, &F->nwb}) a->alloc(3 * size_t(nB));
    // FP64 arrays that these equations do not use
    if (prec.momentum == 32) { gradU.free(); gradUb.free(); for (auto* a : {&MU2.diag, &MU2.upper, &MU2.lower, &MU2.source, &MU2.ic, &MU2.bc}) a->free(); }
    if (prec.turbulence == 32) { tGradU.free(); tGradUb.free(); }
    F->rowSum.alloc(nC); F->omegaWall.alloc(nC); F->sums.alloc(9);
    for (auto* a : {&F->iD, &F->e, &F->r}) a->alloc(3 * size_t(nC));
    for (auto* a : {&F->d, &F->b}) a->alloc(3 * size_t(nC));
    { int8_t* ow = F->omegaWall; const int8_t* kd = omega.kind;
      forEach(nC, [=] __device__(long c) { bool wall = false; forBoundaryFaces(mm, c, [&](int, int j) { if (kd[j] == BC_OMEGAWF) wall = true; }); ow[c] = wall; }); }
    // grad(U) can be carried to the next iteration unless the MRF correction overwrites a boundary value that evaluateBCs() set
    for (int j = 0; j < nB; ++j) if (cfg.mrf && hm.mrfFace[nI + j] == 1 && !fixedLike(U.hkind[j])) F->cacheU = false;
    fast = F;
    yF.gs = cfg.gradDefault;
    updateFast();
    CK(cudaStreamSynchronize(curStream()));
    return true;
}

// geometry, adjacency and what is sized by the faces; again for every position of a moving mesh
void Simple::updateFast()
{
    FastData* F = fast.get(); F->gUCached = F->gPCached = false;
    DM mm = m; const int nC = m.nC, nB = m.nB, nI = m.nI, nF = m.nF;
    const size_t nnz = size_t(nF) + nI;
    F->nb.alloc(nnz); F->fs.alloc(nnz); F->off.alloc(nnz); F->D.alloc(3 * nnz); F->o.alloc(nnz);
    for (auto* a : {&F->Sf, &F->cv, &F->dP, &F->dN, &F->fc}) a->alloc(3 * size_t(nF));
    for (auto* a : {&F->w, &F->ndc, &F->magSf}) a->alloc(nF);
    F->lu.alloc(2 * size_t(nI)); F->fk.alloc(3 * size_t(nI));
    int *nb = F->nb, *fs = F->fs; int16_t* off = F->off; float* D = F->D;
    forEach(nC, [=] __device__(long c) {
        for (int k = mm.cfs[c]; k < mm.cfs[c + 1]; ++k) {
            const int f = mm.cf[k]; const bool isN = f < mm.nI && mm.own[f] != c;
            nb[k] = f >= mm.nI ? ~(f - mm.nI) : (isN ? mm.own[f] : mm.nei[f]) | (mm.per(f) ? FastView::CYC : 0);
            fs[k] = 2 * f + isN;
            const long dl = nb[k] < 0 ? 0 : mm.per(f) ? long(FastView::FAR) : long(nb[k]) - c;   // periodic entries go through nb for their flag
            off[k] = dl > FastView::FAR && dl <= INT16_MAX ? int16_t(dl) : int16_t(FastView::FAR);
            for (int d = 0; d < 3; ++d) D[3 * size_t(k) + d] = float((isN ? mm.cfN(d, f) : mm.cfc(d, f)) - mm.cc(d, c));
        }
    });
    { float *S = F->Sf, *cv = F->cv, *dP = F->dP, *dN = F->dN, *w = F->w, *nd = F->ndc, *ms = F->magSf;
      forEach(nF, [=] __device__(long f) {
        w[f] = float(mm.w[f]); nd[f] = float(mm.ndc[f]); ms[f] = float(mm.magSf[f]);
        for (int d = 0; d < 3; ++d) {
            S[3 * f + d] = float(mm.sf(d, f)); cv[3 * f + d] = float(mm.cv[size_t(d) * mm.nF + f]);
            dP[3 * f + d] = float(mm.cfc(d, f) - mm.cc(d, mm.own[f]));
            dN[3 * f + d] = f < mm.nI ? float(mm.cfN(d, f) - mm.cc(d, mm.nei[f])) : 0.0f;
        }
      }); }
    if (cfg.mrf) {
        F->mrfFlux.alloc(nI); double* mf = F->mrfFlux; const V3 omega_ = cfg.Omega, origin = cfg.origin;
        forEach(nI, [=] __device__(long f) {
            if (mm.mrfFace[f] != 1) { mf[f] = 0; return; }
            const V3 u = cross(omega_, sub(mm.faceCentre(f), origin)); mf[f] = u[0] * mm.sf(0, f) + u[1] * mm.sf(1, f) + u[2] * mm.sf(2, f);
        });
    }
    // gradient vectors of the schemes in use
    for (int base = 0; base < 2; ++base) {
        bool used = false;
        for (const GradSpec& g : {U.gs, p.gs, k.gs, omega.gs, gam.gs, cfg.gradDefault}) used |= (g.base == 1) == (base == 1);
        if (!used) continue;
        F->G[base].alloc(3 * nnz); float* G = F->G[base]; const double *lP = lsP, *lN = lsN;
        forEach(nC, [=] __device__(long c) {
            for (int k = mm.cfs[c]; k < mm.cfs[c + 1]; ++k) {
                const int f = mm.cf[k]; const bool isN = f < mm.nI && mm.own[f] != c;
                for (int d = 0; d < 3; ++d) {
                    double g;
                    if (base) g = isN ? lN[size_t(d) * mm.nF + f] : lP[size_t(d) * mm.nF + f];
                    else if (f >= mm.nI) g = mm.sf(d, f) / mm.V[c];
                    else g = (isN ? -mm.sg(d, f) * mm.w[f] : 1.0 - mm.w[f]) * mm.sf(d, f) / mm.V[c];
                    G[3 * size_t(k) + d] = float(g);
                }
            }
        });
    }
    // cells with boundary faces, both in ascending order
    {
        static DArray<int> key, head; key.alloc(nB); head.alloc(size_t(nB) + 1); F->bcj.alloc(nB);
        int *k = key, *h = head, *fj = F->bcj; const int* own = mm.own; auto pol = thrust::cuda::par(thrustMemory()).on(curStream());
        forEach(nB, [=] __device__(long j) { k[j] = own[nI + j]; fj[j] = int(j); });
        thrust::stable_sort_by_key(pol, k, k + nB, fj);
        forEach(long(nB) + 1, [=] __device__(long j) { h[j] = j < nB && (j == 0 || k[j] != k[j - 1]); });
        const int n = thrust::reduce(pol, h, h + nB);
        thrust::exclusive_scan(pol, h, h + nB + 1, h);
        F->bc.alloc(n); F->bcs.alloc(size_t(n) + 1); int *bc = F->bc, *bcs = F->bcs;
        forEach(nB, [=] __device__(long j) { if (h[j + 1] != h[j]) { bc[h[j]] = k[j]; bcs[h[j]] = int(j); } });
        forEach(1, [=] __device__(long) { bcs[n] = nB; });
    }
    // wall-normal direction: grad(y)/|grad(y)|
    if (cfg.transition) {
        fastGrad(yF, F->nw, F->nwb);
        float* n[2] = {F->nw, F->nwb}; const int cnt[2] = {nC, nB};
        for (int q = 0; q < 2; ++q) { float* g = n[q]; forEach(cnt[q], [=] __device__(long i) {
            const float mg = fmaxf(sqrtf(g[3 * i] * g[3 * i] + g[3 * i + 1] * g[3 * i + 1] + g[3 * i + 2] * g[3 * i + 2]), 1e-15f);
            for (int d = 0; d < 3; ++d) g[3 * i + d] /= mg; }); }
    }
}

// ===================================================================== operators
// grad(F) as gradComponent, for all components at once; LIM: cellLimited<minmod> 1
// wallOnly: g is the gradient of F except that boundary values have changed since; only cells with boundary faces are redone
template <int NC, bool LIM>
void Simple::fastGradient(const Field& F, const float* G, float* g, float* gb, bool wallOnly)
{
    DM mm = m; const FastView v = fast->view(); const int nC = m.nC, nB = m.nB;
    const double *in = F.in, *b = F.b;
    forEach(wallOnly ? v.nBc : nC, [=] __device__(long i_) {
        const long c = wallOnly ? v.bc[i_] : i_;
        double xc[NC]; float a[3 * NC], mx[NC], mn[NC];
        for (int q = 0; q < NC; ++q) { xc[q] = in[size_t(q) * nC + c]; mx[q] = mn[q] = 0; for (int d = 0; d < 3; ++d) a[NC * d + q] = 0; }
        for (int k = mm.cfs[c]; k < mm.cfs[c + 1]; ++k) {
            const int e = v.nb[k], j = e & (FastView::CYC - 1); const bool cyc = NC == 3 && e >= 0 && (e & FastView::CYC);
            const float g0 = G[3 * size_t(k)], g1 = G[3 * size_t(k) + 1], g2 = G[3 * size_t(k) + 2];
            for (int q = 0; q < NC; ++q) {
                const double xn = e < 0 ? b[size_t(q) * nB + ~e] : cyc ? mm.rs[q] * in[size_t(q) * nC + j] : in[size_t(q) * nC + j];
                const float dx = float(xn - xc[q]);
                a[q] += g0 * dx; a[NC + q] += g1 * dx; a[2 * NC + q] += g2 * dx;
                if (LIM) { mx[q] = fmaxf(mx[q], dx); mn[q] = fminf(mn[q], dx); }
            }
        }
        if (LIM) {
            float lim[NC]; for (int q = 0; q < NC; ++q) lim[q] = 1;
            for (int k = mm.cfs[c]; k < mm.cfs[c + 1]; ++k) {
                const float d0 = v.D[3 * size_t(k)], d1 = v.D[3 * size_t(k) + 1], d2 = v.D[3 * size_t(k) + 2];
                for (int q = 0; q < NC; ++q) {
                    const float ex = d0 * a[q] + d1 * a[NC + q] + d2 * a[2 * NC + q];
                    if (ex > 1e-15f) lim[q] = fminf(lim[q], mx[q] / ex); else if (ex < -1e-15f) lim[q] = fminf(lim[q], mn[q] / ex);
                }
            }
            for (int d = 0; d < 3; ++d) for (int q = 0; q < NC; ++q) a[NC * d + q] *= lim[q];
        }
        for (int i = 0; i < 3 * NC; ++i) g[3 * NC * c + i] = a[i];
    });
    fastBoundaryGrad(F, g, gb);
}
// boundary gradient: extrapolated + n*(snGrad - n & g)
void Simple::fastBoundaryGrad(const Field& F, const float* g, float* gb)
{
    DM mm = m; FV fv = view(const_cast<Field&>(F), m); const int NC = F.nComp;
    forEach(m.nB, [=] __device__(long j) {
        const int f = mm.nI + int(j), P = mm.own[f]; const float* a = g + 3 * NC * size_t(P);
        const float n[3] = {float(mm.nf(0, f)), float(mm.nf(1, f)), float(mm.nf(2, f))};
        for (int q = 0; q < NC; ++q) {
            const float corr = float(bcSnGrad(mm, fv, q, int(j))) - (n[0] * a[q] + n[1] * a[NC + q] + n[2] * a[2 * NC + q]);
            for (int d = 0; d < 3; ++d) gb[3 * NC * j + NC * d + q] = a[NC * d + q] + n[d] * corr;
        }
    });
}
// gradients of two scalars with the same scheme in one pass
template <bool LIM>
void Simple::fastGradientPair(const Field& E, const Field& F, const float* G, float* ge, float* geb, float* gf, float* gfb)
{
    DM mm = m; const FastView v = fast->view(); const double *x = E.in, *xb = E.b, *y = F.in, *yb = F.b;
    forEach(m.nC, [=] __device__(long c) {
        const double xc = x[c], yc = y[c]; float a[3] = {0, 0, 0}, b[3] = {0, 0, 0}, mxa = 0, mna = 0, mxb = 0, mnb = 0;
        for (int k = mm.cfs[c]; k < mm.cfs[c + 1]; ++k) {
            const int e = v.nb[k], j = e & (FastView::CYC - 1); const float* gk = G + 3 * size_t(k);
            const float dx = float((e < 0 ? xb[~e] : x[j]) - xc), dy = float((e < 0 ? yb[~e] : y[j]) - yc);
            for (int d = 0; d < 3; ++d) { a[d] += gk[d] * dx; b[d] += gk[d] * dy; }
            if (LIM) { mxa = fmaxf(mxa, dx); mna = fminf(mna, dx); mxb = fmaxf(mxb, dy); mnb = fminf(mnb, dy); }
        }
        if (LIM) {
            float la = 1, lb = 1;
            for (int k = mm.cfs[c]; k < mm.cfs[c + 1]; ++k) {
                const float* D = v.D + 3 * size_t(k); const float ea = D[0] * a[0] + D[1] * a[1] + D[2] * a[2], eb = D[0] * b[0] + D[1] * b[1] + D[2] * b[2];
                if (ea > 1e-15f) la = fminf(la, mxa / ea); else if (ea < -1e-15f) la = fminf(la, mna / ea);
                if (eb > 1e-15f) lb = fminf(lb, mxb / eb); else if (eb < -1e-15f) lb = fminf(lb, mnb / eb);
            }
            for (int d = 0; d < 3; ++d) { a[d] *= la; b[d] *= lb; }
        }
        for (int d = 0; d < 3; ++d) { ge[3 * c + d] = a[d]; gf[3 * c + d] = b[d]; }
    });
    fastBoundaryGrad(E, ge, geb); fastBoundaryGrad(F, gf, gfb);
}
void Simple::fastGradPair(const Field& E, float* ge, float* geb, const Field& F, float* gf, float* gfb)
{
    if (E.gs.base != F.gs.base || E.gs.limited != F.gs.limited) { fastGrad(E, ge, geb); fastGrad(F, gf, gfb); return; }
    const float* G = fast->G[E.gs.base == 1];
    if (E.gs.limited) fastGradientPair<true>(E, F, G, ge, geb, gf, gfb); else fastGradientPair<false>(E, F, G, ge, geb, gf, gfb);
}
void Simple::fastGrad(const Field& F, float* g, float* gb, bool wallOnly)
{
    const float* G = fast->G[F.gs.base == 1];
    if (F.nComp == 3) { if (F.gs.limited) fastGradient<3, true>(F, G, g, gb, wallOnly); else fastGradient<3, false>(F, G, g, gb, wallOnly); }
    else { if (F.gs.limited) fastGradient<1, true>(F, G, g, gb, wallOnly); else fastGradient<1, false>(F, G, g, gb, wallOnly); }
}
// limiter of the non-orthogonal correction: |uncorrected snGrad|^2, |correction|^2; lc < 0: plain 'corrected'
__device__ static inline float snLimiter(float lc, float un2, float cm2)
{
    return lc < 0 ? 1.0f : fminf(lc * sqrtf(un2) / ((1 - lc) * sqrtf(cm2) + 1e-15f), 1.0f);
}
// w*(P - N) + N
__device__ static inline float lerpf(float w, float P, float N) { return w * (P - N) + N; }

// completed diagonal and source of component c, source optionally - V*grad(p), then the linear solve
void Simple::fastSolve(Matrix& M, const double* src0, const float* gp, Field& F, int c, const SolverCtl& ctl, bool symmetric, const char* name, bool reuse)
{
    DM mm = m; const FastView v = fast->view(); const int nC = m.nC, nB = m.nB;
    double *d = dTmp, *b = bTmp; const double *dg = M.diag, *src = src0 + size_t(c) * nC, *ic = M.ic.p + size_t(c) * nB, *bc = M.bc.p + size_t(c) * nB;
    forEach(nC, [=] __device__(long i) { d[i] = dg[i]; b[i] = gp ? src[i] - mm.V[i] * gp[3 * i + c] : src[i]; });
    forEach(v.nBc, [=] __device__(long q) {
        const int i = v.bc[q]; for (int k = v.bcs[q]; k < v.bcs[q + 1]; ++k) { d[i] += ic[v.bcj[k]]; b[i] += bc[v.bcj[k]]; }
    });
    solveSystem(M, d, b, F, c, ctl, symmetric, name, reuse);
}

// ---------------------------------------------------------------- mixed-precision smoothSolver
// Coloured (sym)GaussSeidel on the correction: r = b - A x once in FP64, then FP32 sweeps on A e = r and x += e. The iterates are those of
// smoothSolver up to FP32 rounding of e. Solves that reduce the residual by more than a few orders (relTol < 1e-3) add e to x after every
// iteration and compute r again, in FP64. A symmetric sweep ends with
// colour 0: the next one need not start with it, and its residual is zero, so both are skipped. All components of
// a vector are swept together; each stops when it has converged. Residual normalisation and convergence test are OpenFOAM's.
bool Simple::fastSmootherFits(const SolverCtl& c) const
{
    return c.sweepPrecision == 32 && ofs.coloured && c.name == "smoothSolver" && (c.smoother == "symGaussSeidel" || c.smoother == "GaussSeidel");
}
struct SmoothCtl { double tol, relTol; int maxIter, minIter, inc; };
// this component needs another iteration. The others keep their values, as in one solve per component: where the tolerance is loose, the
// iterate at which a component stops matters.
__device__ static inline bool active(const SolveState& s, const SmoothCtl& c)
{
    return (s.iters < c.maxIter && !converged(s.fin, s.init, c.tol, c.relTol)) || s.iters < c.minIter;
}
// sums: normFactor and sum|r| per component
template <int NC>
__global__ void kSmoothStart(const double* sums, SolveState* s, SmoothCtl c, CondHandle h)
{
    bool more = false;
    for (int q = 0; q < NC; ++q) {
        s[q] = SolveState{}; s[q].nf = sums[q] + SOLVER_SMALL; s[q].init = s[q].fin = sums[NC + q] / s[q].nf;
        more |= c.minIter > 0 || !converged(s[q].fin, s[q].init, c.tol, c.relTol);
    }
    h.set(more ? 1u : 0u);
}
template <int NC>
__global__ void kSmoothStep(const double* sums, SolveState* s, SmoothCtl c, CondHandle h)
{
    bool more = false;
    for (int q = 0; q < NC; ++q) {
        if (!active(s[q], c)) continue;
        s[q].fin = sums[q] / s[q].nf; s[q].iters += c.inc;
        more |= active(s[q], c);
    }
    h.set(more ? 1u : 0u);
}
// neighbour of entry k of cell c; cyc: across the periodic boundary
__device__ static inline int neighbour(const FastView& v, long c, int k, bool& cyc)
{
    const int q = v.off[k]; cyc = false;
    if (q != FastView::FAR) return int(c) + q;
    const int e = v.nb[k]; cyc = e & FastView::CYC; return e & (FastView::CYC - 1);
}
// one colour of a Gauss-Seidel sweep
template <int NC>
__global__ void kSweepColour(int n, const int* order, const int* cfs, FastView v, const float* o, const float* iD, const float* r, float* e, float s0, float s1, float s2, const SolveState* st, SmoothCtl ctl)
{
    FOR_N(i, n);
    const int c = order[i]; const float rs[3] = {s0, s1, s2}; float a[NC];
    for (int q = 0; q < NC; ++q) a[q] = r[size_t(NC) * c + q];
    for (int k = cfs[c]; k < cfs[c + 1]; ++k) {
        bool cyc; const int j = neighbour(v, c, k, cyc); const float w = o[k];
        for (int q = 0; q < NC; ++q) { const float x = e[size_t(NC) * j + q]; a[q] -= w * (NC == 3 && cyc ? rs[q] * x : x); }
    }
    for (int q = 0; q < NC; ++q) if (active(st[q], ctl)) e[size_t(NC) * c + q] = a[q] * iD[size_t(NC) * c + q];
}

template <int NC>
void Simple::fastSmooth(Field& F, const SolverCtl& ctl, const char* const* names)
{
    if (slotNames.size() + NC > slots.n) throw std::runtime_error("too many solves per iteration");
    SolveState* st = slots.p + slotNames.size(); for (int q = 0; q < NC; ++q) slotNames.push_back(names[q]);
    DM mm = m; FastData& D = *fast; const FastView v = D.view(); const int nC = m.nC;
    const float *o = D.o, *iD = D.iD; float *e = D.e, *r = D.r; const double *d = D.d, *b = D.b; double *x = F.in, *sc = D.sums;
    const SmoothCtl sc_{ctl.tol, ctl.relTol, ctl.maxIter, ctl.minIter, ctl.nSweeps};
    const LduAddr& a = ofs.addr(); const int nCol = int(a.colourStart.size()) - 1; const bool sym = ctl.smoother == "symGaussSeidel" && nCol > 1;
    const int *col = a.colour, *order = a.colourOrder; const int r0 = sym ? a.colourStart[1] : 0;
    auto colour = [&](int L) {
        const int n = a.colourStart[L + 1] - a.colourStart[L];
        if (n) kSweepColour<NC><<<nblk(n), TPB, 0, curStream()>>>(n, a.colourOrder.p + a.colourStart[L], mm.cfs, v, o, iD, r, e, float(mm.rs[0]), float(mm.rs[1]), float(mm.rs[2]), st, sc_);
        CK(cudaGetLastError());
    };
    const bool refine = ctl.relTol < 1e-3;
    auto record = [&] {
        deviceWhile([&](CondHandle h) {
            double* mean = sc + 2 * NC;   // gSum(x) per component -> 2..: kept behind the normFactor sums
            static_assert(3 * NC <= 9);
            devSum<NC>(nC, [=] __device__(long c, double* s) { for (int q = 0; q < NC; ++q) s[q] += x[size_t(q) * nC + c]; }, mean);
            devSum<2 * NC>(nC, [=] __device__(long c, double* s) {
                double ax[NC], xc[NC]; float row[NC];
                for (int q = 0; q < NC; ++q) { xc[q] = x[size_t(q) * nC + c]; ax[q] = d[size_t(NC) * c + q] * xc[q]; row[q] = 0; }
                for (int k = mm.cfs[c]; k < mm.cfs[c + 1]; ++k) {
                    bool cyc; const int j = neighbour(v, c, k, cyc); const float w = o[k];
                    for (int q = 0; q < NC; ++q) { const bool neg = NC == 3 && cyc && mm.rs[q] < 0; const float wq = neg ? -w : w; ax[q] += double(wq) * x[size_t(q) * nC + j]; row[q] += wq; }
                }
                for (int q = 0; q < NC; ++q) {
                    const double bq = b[size_t(NC) * c + q], t = (d[size_t(NC) * c + q] + row[q]) * (mean[q] / nC), res = bq - ax[q];
                    r[size_t(NC) * c + q] = float(res); e[size_t(NC) * c + q] = sym && col[c] == 0 ? float(res) * iD[size_t(NC) * c + q] : 0.0f;   // first update of colour 0
                    s[q] += fabs(ax[q] - t) + fabs(bq - t); s[NC + q] += fabs(res);
                }
            }, sc);
            kSmoothStart<NC><<<1, 1, 0, curStream()>>>(sc, st, sc_, h); CK(cudaGetLastError());
        }, [&](CondHandle h) {
            for (int s = 0; s < ctl.nSweeps; ++s) {
                for (int L = sym ? 1 : 0; L < nCol; ++L) colour(L);
                if (sym) for (int L = nCol - 2; L >= 0; --L) colour(L);   // the last colour would only repeat its update
            }
            if (refine) {
                forEach(nC, [=] __device__(long c) { for (int q = 0; q < NC; ++q) if (active(st[q], sc_)) x[size_t(q) * nC + c] += double(e[size_t(NC) * c + q]); });
                devSum<NC>(nC, [=] __device__(long c, double* s) {
                    double ax[NC]; for (int q = 0; q < NC; ++q) ax[q] = d[size_t(NC) * c + q] * x[size_t(q) * nC + c];
                    for (int k = mm.cfs[c]; k < mm.cfs[c + 1]; ++k) {
                        bool cyc; const int j = neighbour(v, c, k, cyc); const float w = o[k];
                        for (int q = 0; q < NC; ++q) { const bool neg = NC == 3 && cyc && mm.rs[q] < 0; ax[q] += double(neg ? -w : w) * x[size_t(q) * nC + j]; }
                    }
                    for (int q = 0; q < NC; ++q) {
                        const double res = b[size_t(NC) * c + q] - ax[q]; s[q] += fabs(res);
                        r[size_t(NC) * c + q] = float(res); e[size_t(NC) * c + q] = sym && col[c] == 0 ? float(res) * iD[size_t(NC) * c + q] : 0.0f;
                    }
                }, sc);
            } else devSum<NC>(nC - r0, [=] __device__(long i, double* s) {
                const int c = order[r0 + i]; float a[NC]; for (int q = 0; q < NC; ++q) a[q] = r[size_t(NC) * c + q] - e[size_t(NC) * c + q] / iD[size_t(NC) * c + q];
                for (int k = mm.cfs[c]; k < mm.cfs[c + 1]; ++k) {
                    bool cyc; const int j = neighbour(v, c, k, cyc); const float w = o[k];
                    for (int q = 0; q < NC; ++q) { const float y = e[size_t(NC) * j + q]; a[q] -= w * (NC == 3 && cyc ? float(mm.rs[q]) * y : y); }
                }
                for (int q = 0; q < NC; ++q) s[q] += double(fabsf(a[q]));
            }, sc);
            kSmoothStep<NC><<<1, 1, 0, curStream()>>>(sc, st, sc_, h); CK(cudaGetLastError());
        });
    };
    D.graphs.run({&ctl, x, st}, record);
    if (!refine) forEach(nC, [=] __device__(long c) { for (int q = 0; q < NC; ++q) if (st[q].iters > 0) x[size_t(q) * nC + c] += double(e[size_t(NC) * c + q]); });
}

// ===================================================================== momentum and pressure
void Simple::fastMomentumAndPressure()
{
    StageClock clock(timing, stageTime);
    DM mm = m; FastData& D = *fast;
    if (cfg.mrf) mrfCorrectBoundaryVelocity();
    updateMixedVF(U);
    { FV v = view(U, m); forEach(m.nB, [=] __device__(long j) { if (v.kind[j] == BC_PIOV) piovEvaluate(mm, v, j); }); }
    // U and p have not changed since the previous iteration's turbulence and velocity corrections
    const bool fastU = prec.momentum == 32, fastP = prec.pressure == 32;
    if (!fastU) gradField(U, gradU, gradUb); else if (!D.gUCached) fastGrad(U, D.gU, D.gUb);
    if (!D.gPCached) fastGrad(p, D.gP, D.gPb);
    clock.lap("U.grad");
    if (fastU) fastMomentumEquation(MU); else momentumEquation(MU);
    clock.lap("U.assemble");
    if (!fastU) momentumPredictorSolve(MU);
    else if (!cfg.transient || cfg.momentumPredictor) fastMomentumSolve(MU);
    clock.lap("U.solve");
    D.gUCached = false;
    const int nCorr = cfg.transient ? cfg.nCorr : 1;
    if (!fastP) {
        if (fastU) gradField(p, wk3, fTmp3);   // for simplecCorrection(); momentumPredictorSolve() leaves it too
        for (int corr = 0; corr < nCorr; ++corr) pressureCorrector(MU, corr, nCorr, clock);
        D.gPCached = false; return;
    }
    if (!fastU) {   // what fastMomentumEquation() leaves for fastHbyA()
        double* rs = D.rowSum; const double *up = MU.upper, *lo = MU.lower;
        forEach(m.nC, [=] __device__(long c) { double s = 0; forInternalFaces(mm, c, [&](int f, bool owner) { s += owner ? up[f] : lo[f]; }); rs[c] = s; });
    }
    for (int corr = 0; corr < nCorr; ++corr) {
    fastHbyA(MU);
    fastFluxes();
    const double* rq = cfg.consistent ? rAtU.p : rAU.p;
    clock.lap("p.HbyA");
    fastPressureEquation(rq, corr == nCorr - 1);
    clock.lap("p.solve");
    relaxPressure();
    fastGrad(p, D.gP, D.gPb);
    {
        const int nC = m.nC; double* ui = U.in; const float* gp = D.gP; const double* hb = HbyA;
        forEach(nC, [=] __device__(long c) { for (int q = 0; q < 3; ++q) ui[size_t(q) * nC + c] = hb[size_t(q) * nC + c] - rq[c] * gp[3 * c + q]; });
    }
    updateMixedVF(U); evaluateBCs(U);
    if (cfg.moving) makeRelative(finalOuter && corr == nCorr - 1);
    D.gPCached = true;
    clock.lap("p.correct");
    }
}

bool Simple::momentumNeedsFP64Matrix() const
{
    return prec.momentum != 32 || prec.pressure != 32 || !fastSmootherFits(forThisCorrector(cfg.solU, cfg.solUFinal));
}

// fvm::ddt of a field (see Simple::ddt), per unit volume; a == nullptr: steady
Simple::DdtTerm Simple::ddtTerm(const double* old, const double* oldOld, const double* old3) const
{
    if (!cfg.transient) return {};
    const double r = 1.0 / cfg.deltaT; return {r * ddtC, r * ddtC0, r * ddtC00, r * ddtC000, old, oldOld, old3};
}

// UEqn.H: bounded Gauss linearUpwind/LUST convection, laplacian, explicit stress, MRF source and relaxation
void Simple::fastMomentumEquation(Matrix& M)
{
    DM mm = m; const FastView v = fast->view(); const int nC = m.nC, nI = m.nI, nB = m.nB;
    const double* ph = phi; const double *ni = nut.in, *nb = nut.b, *ui = U.in; const float nu = float(cfg.nu), lc = float(cfg.snGradLimit);
    const float *g = fast->gU, *gb = fast->gUb; float *fc = fast->fc, *lu = fast->lu; double *up = M.upper, *lo = M.lower; const bool dbl = momentumNeedsFP64Matrix(), f32 = fastSmootherFits(forThisCorrector(cfg.solU, cfg.solUFinal));   // f32: the sweeps use the rounded coefficients, so the FP64 matrix must too
    const float blendLin = cfg.lustU ? 0.75f : 0.0f, blendLU = 1.0f - blendLin;
    // all explicit face fluxes into the source (owner frame) and the off-diagonal coefficients
    forEach(nI, [=] __device__(long f) {
        const int P = mm.own[f], N = mm.nei[f]; const bool cyc = mm.per(int(f));
        float s[3] = {1, 1, 1}; if (cyc) for (int q = 0; q < 3; ++q) s[q] = float(mm.rs[q]);
        const float w = v.w[f], nuP = float(ni[P]) + nu, nuN = float(ni[N]) + nu, gm = lerpf(w, nuP, nuN) * v.magSf[f];
        float gP[9], gN[9], a[9];   // gradients in the owner frame and their face value
        for (int i = 0; i < 3; ++i) for (int q = 0; q < 3; ++q) {
            gP[3 * i + q] = g[9 * size_t(P) + 3 * i + q]; gN[3 * i + q] = s[i] * s[q] * g[9 * size_t(N) + 3 * i + q];
            a[3 * i + q] = lerpf(w, gP[3 * i + q], gN[3 * i + q]);
        }
        const float S[3] = {v.Sf[3 * f], v.Sf[3 * f + 1], v.Sf[3 * f + 2]};
        const float trP = (2.0f / 3.0f) * (gP[0] + gP[4] + gP[8]), trN = (2.0f / 3.0f) * (gN[0] + gN[4] + gN[8]);
        float corr[3], cm2 = 0, un2 = 0;
        for (int q = 0; q < 3; ++q) {
            corr[q] = v.cv[3 * f] * a[q] + v.cv[3 * f + 1] * a[3 + q] + v.cv[3 * f + 2] * a[6 + q]; cm2 += corr[q] * corr[q];
            const double uN = ui[size_t(q) * nC + N];
            const float sn = v.ndc[f] * float((cyc ? mm.rs[q] * uN : uN) - ui[size_t(q) * nC + P]); un2 += sn * sn;
        }
        const float lim = gm * snLimiter(lc, un2, cm2);
        const bool fromN = !(ph[f] > 0); const float phf = float(ph[f]);
        const float* d = (fromN ? v.dN : v.dP) + 3 * f; const float* gu = fromN ? gN : gP;
        float dd[3] = {d[0], d[1], d[2]}; if (fromN && cyc) for (int i = 0; i < 3; ++i) dd[i] *= s[i];   // gN is already in the owner frame
        for (int q = 0; q < 3; ++q) {
            const float tP = nuP * (gP[3 * q] * S[0] + gP[3 * q + 1] * S[1] + gP[3 * q + 2] * S[2] - trP * S[q]);
            const float tN = nuN * (gN[3 * q] * S[0] + gN[3 * q + 1] * S[1] + gN[3 * q + 2] * S[2] - trN * S[q]);
            fc[3 * f + q] = lim * corr[q] - phf * blendLU * (dd[0] * gu[q] + dd[1] * gu[3 + q] + dd[2] * gu[6 + q]) + lerpf(w, tP, tN);
        }
        const float wt = blendLin * w + blendLU * (phf >= 0 ? 1.0f : 0.0f), df = v.ndc[f] * gm;
        lu[2 * f] = -wt * phf - df; lu[2 * f + 1] = (1.0f - wt) * phf - df;
        if (dbl && f32) { lo[f] = lu[2 * f]; up[f] = lu[2 * f + 1]; }
        else if (dbl) { const double l = -double(wt) * ph[f] - double(df); lo[f] = l; up[f] = l + ph[f]; }
    });
    // boundary: coefficients and the stress flux
    FV fv = view(U, m); double *ic = M.ic, *bc = M.bc;
    forEach(nB, [=] __device__(long j) {
        const long f = nI + j; const double F_ = ph[f], pg = (nb[j] + double(nu)) * mm.magSf[f]; const float n_ = float(nb[j]) + nu;
        const float* a = gb + 9 * j; const float tr = (2.0f / 3.0f) * (a[0] + a[4] + a[8]);
        for (int q = 0; q < 3; ++q) {
            double vic, vbc, gic, gbc; bcValueCoeffs(mm, fv, q, int(j), vic, vbc); bcGradCoeffs(mm, fv, q, int(j), gic, gbc);
            ic[q * nB + j] = F_ * vic - pg * gic; bc[q * nB + j] = -F_ * vbc + pg * gbc;
            fc[3 * f + q] = n_ * (a[3 * q] * v.Sf[3 * f] + a[3 * q + 1] * v.Sf[3 * f + 1] + a[3 * q + 2] * v.Sf[3 * f + 2] - tr * v.Sf[3 * f + q]);
        }
    });
    // diagonal, source, MRF source and fvMatrix::relax in one pass. The diagonal is formed from the rounded off-diagonals, so that constants are
    // preserved exactly; unbounded: -sum(lower/upper of the other side) = -row + outflow.
    float *o = fast->o, *iD = fast->iD; double *fd = fast->d, *fb = fast->b; const float* gp = fast->gP; const DdtTerm dt = ddtTerm(U0, U00, U000);
    double *dg = M.diag, *src = M.source, *rs = fast->rowSum; const bool bounded = cfg.boundedU, mrf = cfg.mrf; const double alpha = forThisCorrector(cfg.relaxU, cfg.relaxUFinal); const V3 om = cfg.Omega;
    forEach(nC, [=] __device__(long c) {
        double row = 0, out = 0, off = 0, phb = 0, icMax = 0, icMin = 0, ics[3] = {0, 0, 0}, bcs[3] = {0, 0, 0}; float s[3] = {0, 0, 0};
        for (int k = mm.cfs[c]; k < mm.cfs[c + 1]; ++k) {
            const int e = v.nb[k], f = v.fs[k] >> 1; const bool isN = v.fs[k] & 1;
            if (e < 0) {
                const int j = ~e; phb += ph[f];
                double a = 0, b = ic[j]; for (int q = 0; q < 3; ++q) { a = fmax(a, fabs(ic[q * nB + j])); b = fmin(b, ic[q * nB + j]); }
                icMax += a; icMin += b;
                for (int q = 0; q < 3; ++q) { s[q] += fc[3 * size_t(f) + q]; ics[q] += ic[q * nB + j]; bcs[q] += bc[q * nB + j]; }
                o[k] = 0; continue;
            }
            const double a = dbl ? (isN ? lo[f] : up[f]) : double(lu[2 * size_t(f) + !isN]); row += a; off += fabs(a); o[k] = float(a);
            if (!bounded) out += isN ? -ph[f] : ph[f];
            const bool cyc = e & FastView::CYC;
            for (int q = 0; q < 3; ++q) { const float t = fc[3 * size_t(f) + q]; s[q] += isN ? (cyc ? -float(mm.rs[q]) * t : -t) : t; }
        }
        rs[c] = row;
        const double D0 = (bounded ? -row - phb : -row + out) + mm.V[c] * dt.c;
        double D = D0;
        if (alpha > 0) D = fmax(fabs(D0 + icMax), off) / alpha - icMin;
        dg[c] = D;
        V3 x{0, 0, 0}; if (mrf && mm.zone[c]) x = cross(om, at(ui, nC, c));
        for (int q = 0; q < 3; ++q) {
            const double t = double(s[q]) + mm.V[c] * (dt.source(size_t(q) * nC + c) - x[q]) + (D - D0) * ui[size_t(q) * nC + c], dq = D + ics[q];
            src[size_t(q) * nC + c] = t;
            fd[3 * c + q] = dq; iD[3 * c + q] = float(1.0 / dq); fb[3 * c + q] = t + bcs[q] - mm.V[c] * gp[3 * c + q];   // == -grad(p)
        }
    });
}

void Simple::fastMomentumSolve(Matrix& M)
{
    const char* names[3] = {"Ux", "Uy", "Uz"};
    if (fastSmootherFits(forThisCorrector(cfg.solU, cfg.solUFinal))) fastSmooth<3>(U, forThisCorrector(cfg.solU, cfg.solUFinal), names);
    else for (int c = 0; c < 3; ++c) fastSolve(M, M.source, fast->gP, U, c, forThisCorrector(cfg.solU, cfg.solUFinal), false, names[c]);
    evaluateBCs(U);
}

// rAU = 1/A, HbyA = rAU*H (see computeRAUAndH, computeHbyA); SIMPLEC: also H1 and rAtU = 1/(1/rAU - H1)
void Simple::fastHbyA(Matrix& M)
{
    DM mm = m; const FastView v = fast->view(); const int nC = m.nC, nB = m.nB;
    double *ra = rAU, *hb = HbyA, *hbb = HbyAb, *h1 = H1c, *rt = rAtU; const bool simplec = cfg.consistent, of13 = cfg.moving, dbl = momentumNeedsFP64Matrix(); const double* row = fast->rowSum; const float* o = fast->o;
    const double *dg = M.diag, *ic = M.ic, *bc = M.bc, *up = M.upper, *lo = M.lower, *src = M.source, *ui = U.in, *ub = U.b; const int8_t* uk = U.kind;
    forEach(nC, [=] __device__(long c) {
        double D = dg[c], h[3]; for (int q = 0; q < 3; ++q) h[q] = src[size_t(q) * nC + c];
        for (int k = mm.cfs[c]; k < mm.cfs[c + 1]; ++k) {
            const int e = v.nb[k];
            if (e < 0) {
                const int j = ~e; const double av = (ic[j] + ic[nB + j] + ic[2 * nB + j]) / 3.0; D += av;
                for (int q = 0; q < 3; ++q) h[q] += (av - ic[q * nB + j]) * ui[size_t(q) * nC + c] + bc[q * nB + j];
                continue;
            }
            const int f = v.fs[k] >> 1, j = e & (FastView::CYC - 1); const double a = dbl ? ((v.fs[k] & 1) ? lo[f] : up[f]) : double(o[k]); const bool cyc = e & FastView::CYC;
            for (int q = 0; q < 3; ++q) { const double x = ui[size_t(q) * nC + j]; h[q] -= a * (cyc ? mm.rs[q] * x : x); }
        }
        const double V = mm.V[c], r = V / D; ra[c] = r;
        for (int q = 0; q < 3; ++q) hb[size_t(q) * nC + c] = h[q] / D;
        if (simplec) { h1[c] = -row[c] / V; rt[c] = V / (D + row[c]); if (of13 && h1[c] > 0.9 / r) { h1[c] = 0.9 / r; rt[c] = 10 * r; } }   // the limit of simplecCorrection()
    });
    forEach(nB, [=] __device__(long j) {
        const int P = mm.own[mm.nI + j];
        for (int q = 0; q < 3; ++q) hbb[q * nB + j] = (fixedLike(uk[j]) || uk[j] == BC_SLIPMOVE) ? ub[q * nB + j] : hb[size_t(q) * nC + P];
    });
}

// phiHbyA (flux, MRF.makeRelative, SIMPLEC term: see computePhiHbyA, simplecCorrection) and the coefficients of laplacian(rAU|rAtU, p)
void Simple::fastFluxes()
{
    DM mm = m; const FastView v = fast->view(); const int nC = m.nC, nI = m.nI;
    const bool simplec = cfg.consistent, mrf = cfg.mrf, round32 = prec.pressureMatrix == 32;
    const double *ra = rAU, *rt = rAtU, *rq = simplec ? rAtU.p : rAU.p, *pin = p.in, *hbb = HbyAb, *mf = fast->mrfFlux; const float* gp = fast->gP; const float lc = float(cfg.snGradLimit);
    double *ph2 = phiHbyA, *hb = HbyA, *up = Mp.upper; FV pv = view(p, m); const double* dd = cfg.transient ? ddtFlux.p : nullptr;   // ddtCorr, zero-filtered in the MRF zone
    forEach(nI, [=] __device__(long f) {
        const int P = mm.own[f], N = mm.nei[f];
        double x = faceFlux(mm, f, hb, hbb); if (dd && !(mrf && mm.mrfFace[f] != 0)) x += faceLerp(mm, f, ra[P], ra[N]) * dd[f]; if (mrf) x -= mf[f];
        if (simplec) {
            const bool cyc = mm.per(int(f)); const float un = v.ndc[f] * float(pin[N] - pin[P]); float corr = 0;
            for (int d = 0; d < 3; ++d) { const float gN = gp[3 * size_t(N) + d]; corr += v.cv[3 * f + d] * lerpf(v.w[f], gp[3 * size_t(P) + d], cyc ? float(mm.rs[d]) * gN : gN); }
            const float sg = un + snLimiter(lc, un * un, corr * corr) * corr;
            x += double(lerpf(v.w[f], float(rt[P] - ra[P]), float(rt[N] - ra[N])) * sg * v.magSf[f]);
        }
        const double cf = mm.ndc[f] * (faceLerp(mm, f, rq[P], rq[N]) * mm.magSf[f]);
        ph2[f] = x; up[f] = round32 ? double(float(cf)) : cf;   // rounded, so that the solver can store it in FP32 without loss
    });
    forEach(m.nB, [=] __device__(long j) {
        const long f = nI + j; const int P = mm.own[f];
        double x = faceFlux(mm, f, hb, hbb); if (dd && !(mrf && mm.mrfFace[f] != 0)) x += ra[P] * dd[f]; if (mrf && mm.mrfFace[f] == 1) x = 0;
        if (simplec) x += (rt[P] - ra[P]) * bcSnGrad(mm, pv, 0, int(j)) * mm.magSf[f];
        ph2[f] = x;
    });
    if (simplec) forEach(nC, [=] __device__(long c) { const double dr = ra[c] - rt[c]; for (int q = 0; q < 3; ++q) hb[size_t(q) * nC + c] -= dr * gp[3 * c + q]; });
}

// see solvePressureEquation. The matrix is assembled once; the non-orthogonal correctors change only the source.
void Simple::fastPressureEquation(const double* rq, bool lastCorr)
{
    DM mm = m; const FastView v = fast->view(); const int nC = m.nC, nI = m.nI, nB = m.nB, nF = m.nF;
    double *up = Mp.upper, *dg = Mp.diag, *d = dTmp, *b = bTmp, *ic = Mp.ic, *bc = Mp.bc, *div = wk4; float* fc = fast->fc;
    const double *ph2 = phiHbyA, *pin = p.in; const float lc = float(cfg.snGradLimit); double* gB = sTmp; FV pv = view(p, m);
    forEach(nB, [=] __device__(long j) { const int P = mm.own[nI + j]; gB[j] = rq[P] * mm.magSf[nI + j]; });
    forEach(nC, [=] __device__(long c) {
        double s = 0, a = 0;
        for (int k = mm.cfs[c]; k < mm.cfs[c + 1]; ++k) { const int f = v.fs[k] >> 1; if (v.fs[k] & 1) s -= ph2[f]; else s += ph2[f]; if (v.nb[k] >= 0) a -= up[f]; }
        div[c] = s; dg[c] = a;
    });
    const float* gp = fast->gP;
    for (int nc = 0; nc <= cfg.nNonOrth; ++nc) {
        updateTotalPressure();
        fastGrad(p, fast->gP, fast->gPb, nc == 0);   // gP still holds grad(p) of the predictor
        forEach(nB, [=] __device__(long j) { double gic, gbc; bcGradCoeffs(mm, pv, 0, int(j), gic, gbc); ic[j] = gB[j] * gic; bc[j] = -gB[j] * gbc; });
        forEach(nI, [=] __device__(long f) {
            const int P = mm.own[f], N = mm.nei[f]; const bool cyc = mm.per(int(f)); float corr = 0;
            for (int d = 0; d < 3; ++d) { const float gN = gp[3 * size_t(N) + d]; corr += v.cv[3 * f + d] * lerpf(v.w[f], gp[3 * size_t(P) + d], cyc ? float(mm.rs[d]) * gN : gN); }
            const float u = float(up[f]), un = v.ndc[f] * float(pin[N] - pin[P]);
            fc[f] = u / v.ndc[f] * snLimiter(lc, un * un, corr * corr) * corr;
        });
        forEach(nC, [=] __device__(long c) {
            double s = div[c];
            for (int k = mm.cfs[c]; k < mm.cfs[c + 1]; ++k) if (v.nb[k] >= 0) { const double t = fc[v.fs[k] >> 1]; if (v.fs[k] & 1) s += t; else s -= t; }
            b[c] = s; if (nc == 0) d[c] = dg[c];
        });
        forEach(v.nBc, [=] __device__(long q) {
            const int i = v.bc[q]; for (int k = v.bcs[q]; k < v.bcs[q + 1]; ++k) { if (nc == 0) d[i] += ic[v.bcj[k]]; b[i] += bc[v.bcj[k]]; }
        });
        // the last solve of a time step has its own controls; what the previous solve prepared for this matrix serves it if both use the same cycle
        const bool finalP = cfg.transient && finalOuter && lastCorr && nc == cfg.nNonOrth; const SolverCtl& ctl = finalP ? cfg.solPFinal : cfg.solP;
        auto mixedCycle = [](const SolverCtl& c) { return c.name == "GAMG" && c.smoother == "Chebyshev" && c.cyclePrecision != 64; };
        const bool reuse = nc > 0 && (!finalP || (mixedCycle(cfg.solP) && mixedCycle(cfg.solPFinal) && cfg.solP.cyclePrecision == cfg.solPFinal.cyclePrecision));
        ofs.guess = pressureGuess(ctl); ofs.psiKept = reuse; ofs.coefsFitFloat = prec.pressureMatrix == 32;
        solveSystem(Mp, d, b, p, 0, ctl, true, "p", reuse);
        ofs.psiKept = ofs.coefsFitFloat = false; ofs.guess = nullptr;
        evaluateBCs(p);
    }
    // phi = phiHbyA - pEqn.flux()
    double* ph = phi;
    forEach(nF, [=] __device__(long f) {
        const double fl = f < nI ? up[f] * (pin[mm.nei[f]] - pin[mm.own[f]]) + double(fc[f]) : ic[f - nI] * pin[mm.own[f]] - bc[f - nI];
        ph[f] = ph2[f] - fl;
    });
}

// ===================================================================== turbulence
// k-omega SST functions in FP32 (see SST in simple.cuh)
struct FastSST {
    float aK1, aK2, aO1, aO2, g1, g2, b1, b2, bs, a1, bb1, c1, nu; bool transition;
    __device__ float F2(float k, float om, float y) const
    {
        const float a = fminf(fmaxf((2.0f / bs) * sqrtf(k) / (om * y), 500.0f * nu / (y * y * om)), 100.0f);
        return tanhf(a * a);
    }
    __device__ float F1(float k, float om, float y, float CD) const
    {
        const float sk = sqrtf(k), y2 = y * y;
        const float a = fminf(fminf(fmaxf((1.0f / bs) * sk / (om * y), 500.0f * nu / (y2 * om)), (4 * aO2) * k / (fmaxf(CD, 1.0e-10f) * y2)), 10.0f);
        const float a2 = a * a, f1 = tanhf(a2 * a2);
        if (!transition) return f1;
        float r = fminf(y * sk / nu / 120.0f, 100.0f); r *= r; r *= r; r *= r;   // (Ry/120)^8
        return fmaxf(f1, expf(-r));
    }
    __device__ float nut(float k, float om, float y, float S2) const { return a1 * k / fmaxf(a1 * om, bb1 * F2(k, om, y) * sqrtf(S2)); }
};
static FastSST fastSST(const SST& s)
{
    return {float(s.alphaK1), float(s.alphaK2), float(s.alphaOmega1), float(s.alphaOmega2), float(s.gamma1), float(s.gamma2), float(s.beta1), float(s.beta2),
            float(s.betaStar), float(s.a1), float(s.b1), float(s.c1), float(s.nu), s.transition};
}
__device__ static inline float symm2(const float* t)   // 2*magSqr(symm(t))
{
    const float xy = 0.5f * (t[1] + t[3]), xz = 0.5f * (t[2] + t[6]), yz = 0.5f * (t[5] + t[7]);
    return 2 * (t[0] * t[0] + t[4] * t[4] + t[8] * t[8] + 2 * (xy * xy + xz * xz + yz * yz));
}

void Simple::fastTurbulence()
{
    if (prec.turbulence != 32) { turbulence(); return; }
    StageClock clock(timing, stageTime);
    FastData& D = *fast; const int nC = m.nC, nB = m.nB; DM mm = m; const FastView v = D.view();
    fastGrad(U, D.gU, D.gUb); D.gUCached = D.cacheU;
    {   // divU, S2, GbyNu0, G
        const float *g = D.gU, *gb = D.gUb; const double *ni = nut.in, *ph = phi, *mf = cfg.moving ? meshPhi.p : nullptr; double *dv = divU, *s2 = S2, *s2b = S2b, *gn = GbyNu0, *Gp = G;
        forEach(nC, [=] __device__(long c) {
            double s = 0; for (int k = mm.cfs[c]; k < mm.cfs[c + 1]; ++k) { const int f = v.fs[k] >> 1; const double x = mf ? ph[f] + mf[f] : ph[f]; if (v.fs[k] & 1) s -= x; else s += x; }   // of the absolute flux
            dv[c] = s / mm.V[c];
            const float* t = g + 9 * c; const float S = symm2(t), tr = t[0] + t[4] + t[8];
            const float gg = S - (2.0f / 3.0f) * tr * tr;   // gradU && dev(twoSymm(gradU))
            s2[c] = S; gn[c] = gg; Gp[c] = ni[c] * gg;
        });
        forEach(nB, [=] __device__(long j) { s2b[j] = symm2(gb + 9 * j); });
    }
    clock.lap("T.grad");
    omegaWallFunction();
    {   // CDkOmega, F1, F23
        fastGradPair(k, D.g1, D.g1b, omega, D.gO, D.gOb);
        const FastSST s = fastSST(sst()); const float *gk = D.g1, *gkb = D.g1b, *go = D.gO, *gob = D.gOb;
        const double *ki = k.in, *kb = k.b, *oi = omega.in, *ob = omega.b, *yi = yF.in, *ybb = yF.b; double *cd = CDk, *cdb = CDkb, *f1 = F1, *f1b = F1b, *f23 = F23, *f23b = F23b;
        auto blend = [=] __device__(const float* a, const float* b, double k_, double o_, double y_, double& cdo, double& f1o, double& f23o) {
            const float kk = float(k_), o = float(o_), y = float(y_), c = 2 * s.aO2 * (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / o;
            cdo = c; f1o = s.F1(kk, o, y, c); f23o = s.F2(kk, o, y);
        };
        forEach(nC, [=] __device__(long c) { blend(gk + 3 * c, go + 3 * c, ki[c], oi[c], yi[c], cd[c], f1[c], f23[c]); });
        forEach(nB, [=] __device__(long j) { blend(gkb + 3 * j, gob + 3 * j, kb[j], ob[j], ybb[j], cdb[j], f1b[j], f23b[j]); });
    }
    // wall values of k for its equation; they do not depend on omega
    updateMixedVF(k);
    kLowReWallFunction();
    fastGrad(k, D.g1, D.g1b, true);   // that of the blending functions, with the new wall values
    if (pairedKOmega()) fastKOmegaFaces();
    clock.lap("T.prep");
    fastOmega();
    clock.lap("T.omega");
    fastK();
    clock.lap("T.k");
    fastNut();
    if (cfg.transition) fastGamma();
    clock.lap("T.gamma");
}

void Simple::fastNut()
{
    const int nC = m.nC, nB = m.nB; const FastSST s = fastSST(sst());
    const double *ki = k.in, *kb = k.b, *oi = omega.in, *ob = omega.b, *yi = yF.in, *ybb = yF.b, *s2 = S2, *s2b = S2b; double *ni = nut.in, *nb = nut.b; const int8_t* nk = nut.kind;
    forEach(nC, [=] __device__(long c) { ni[c] = s.nut(float(ki[c]), float(oi[c]), float(yi[c]), float(s2[c])); });
    forEach(nB, [=] __device__(long j) {
        if (nk[j] == BC_NUTSPALDING) return;
        nb[j] = nk[j] == BC_NUTLOWRE ? 0.0 : double(s.nut(float(kb[j]), float(ob[j]), float(ybb[j]), float(s2b[j])));
    });
    correctNutWall();
}

// owner weight of limitedLinear 1; a: gradient in the upwind cell, df = F_N - F_P
__device__ static inline float limitedLinearWeight(const DM& mm, const FastView& v, long f, float phf, bool fromN, bool cyc, const float* a, float df)
{
    float gc = 0;
    for (int d = 0; d < 3; ++d) {   // neighbour centre - owner centre, in the owner frame
        const float s = cyc ? float(mm.rs[d]) : 1.0f, dd = v.dP[3 * f + d] - s * v.dN[3 * f + d]; gc += dd * (fromN ? s : 1.0f) * a[d];
    }
    const float r = fabsf(gc) >= 1000 * fabsf(df) ? 2000 * (gc >= 0 ? 1.0f : -1.0f) * (df >= 0 ? 1.0f : -1.0f) - 1 : 2 * (gc / df) - 1;
    const float lim = fminf(fmaxf(2.0f * r, 0.0f), 1.0f);
    return lim * v.w[f] + (1.0f - lim) * (phf >= 0 ? 1.0f : 0.0f);
}
// explicit flux, lower and upper coefficient of internal face f for convection (phf) and diffusion (gm = diffusivity*magSf); g: gradient of x
struct ScalarFace { float s, lo, up; };
__device__ static inline ScalarFace scalarFace(const DM& mm, const FastView& v, long f, int P, int N, bool cyc, float phf, float gm, float lc, const double* x, const float* g, bool linearUpwind, bool limited)
{
    const float* gP = g + 3 * size_t(P); const float* gN = g + 3 * size_t(N); const float w = v.w[f]; float corr = 0;
    for (int d = 0; d < 3; ++d) corr += v.cv[3 * f + d] * lerpf(w, gP[d], cyc ? float(mm.rs[d]) * gN[d] : gN[d]);
    const float df = float(x[N] - x[P]), un = v.ndc[f] * df; const bool fromN = !(phf > 0); const float* gu = fromN ? gN : gP;
    float s = gm * snLimiter(lc, un * un, corr * corr) * corr;
    if (linearUpwind) { const float* d = (fromN ? v.dN : v.dP) + 3 * f; s -= phf * (d[0] * gu[0] + d[1] * gu[1] + d[2] * gu[2]); }
    const float wt = limited ? limitedLinearWeight(mm, v, f, phf, fromN, cyc, gu, df) : phf >= 0 ? 1.0f : 0.0f, dc = v.ndc[f] * gm;
    return {s, -wt * phf - dc, (1.0f - wt) * phf - dc};
}

// Faces of a scalar transport equation: upwind or limitedLinear 1 convection, optionally the
// linearUpwind correction, and -laplacian(D, F) with D = diffusivity(cell) inside and diffusivity(~j) on boundary face j.
template <class Diff>
void Simple::fastScalarFaces(Matrix& M, Field& F, const float* g, bool limited, bool linearUpwind, const SolverCtl& ctl, Diff diffusivity)
{
    DM mm = m; const FastView v = fast->view(); const float lc = float(cfg.snGradLimit);
    const double *ph = phi, *x = F.in; double *up = M.upper, *lo = M.lower; float* fc = fast->fc; const bool dbl = !fastSmootherFits(ctl);
    forEach(m.nI, [=] __device__(long f) {
        const int P = mm.own[f], N = mm.nei[f];
        const ScalarFace r = scalarFace(mm, v, f, P, N, mm.per(int(f)), float(ph[f]), lerpf(v.w[f], diffusivity(P), diffusivity(N)) * v.magSf[f], lc, x, g, linearUpwind, limited);
        fc[3 * f] = r.s; fc[3 * f + 1] = r.lo; fc[3 * f + 2] = r.up;
        if (dbl) { lo[f] = r.lo; up[f] = double(r.lo) + ph[f]; }
    });
    fastScalarBoundary(M, F, diffusivity);
}
template <class Diff>
void Simple::fastScalarBoundary(Matrix& M, Field& F, Diff diffusivity)
{
    DM mm = m; const int nI = m.nI; const double* ph = phi; double *ic = M.ic, *bc = M.bc; FV fv = view(F, m);
    forEach(m.nB, [=] __device__(long j) {
        double vic, vbc, gic, gbc; bcValueCoeffs(mm, fv, 0, int(j), vic, vbc); bcGradCoeffs(mm, fv, 0, int(j), gic, gbc);
        const double F_ = ph[nI + j], pg = double(diffusivity(~int(j))) * mm.magSf[nI + j];
        ic[j] = F_ * vic - pg * gic; bc[j] = -F_ * vbc + pg * gbc;
    });
}
// effective diffusivity of k or omega in cell c, or on boundary face ~c
struct SSTDiffusivity {
    const double *f1, *f1b, *ni, *nb; float a1, a2, nu;
    __device__ float operator()(int c) const { const float F = float(c >= 0 ? f1[c] : f1b[~c]), nt = float(c >= 0 ? ni[c] : nb[~c]); return (F * (a1 - a2) + a2) * nt + nu; }
};
bool Simple::pairedKOmega() const { return fastSmootherFits(forThisCorrector(cfg.solOmega, cfg.solOmegaFinal)) && fastSmootherFits(forThisCorrector(cfg.solK, cfg.solKFinal)); }   // else assembled one by one
// the faces of the omega and k equations in one pass (into fc and fk): same fluxes, geometry, F1 and nut
void Simple::fastKOmegaFaces()
{
    DM mm = m; const FastView v = fast->view(); const FastSST s = fastSST(sst()); const float lc = float(cfg.snGradLimit);
    const SSTDiffusivity dO{F1, F1b, nut.in, nut.b, s.aO1, s.aO2, s.nu}, dK{F1, F1b, nut.in, nut.b, s.aK1, s.aK2, s.nu};
    const double *ph = phi, *xo = omega.in, *xk = k.in, *f1 = F1, *ni = nut.in; const float *go = fast->gO, *gk = fast->g1; float *fo = fast->fc, *fk = fast->fk;
    const bool luO = cfg.omegaLinearUpwind, luK = cfg.kLinearUpwind;
    forEach(m.nI, [=] __device__(long f) {
        const int P = mm.own[f], N = mm.nei[f]; const bool cyc = mm.per(int(f)); const float phf = float(ph[f]), w = v.w[f], S = v.magSf[f];
        const float FP = float(f1[P]), FN = float(f1[N]), tP = float(ni[P]), tN = float(ni[N]);
        auto gamma = [&](float a1, float a2) { return lerpf(w, (FP * (a1 - a2) + a2) * tP + s.nu, (FN * (a1 - a2) + a2) * tN + s.nu) * S; };
        const ScalarFace a = scalarFace(mm, v, f, P, N, cyc, phf, gamma(s.aO1, s.aO2), lc, xo, go, luO, false), b = scalarFace(mm, v, f, P, N, cyc, phf, gamma(s.aK1, s.aK2), lc, xk, gk, luK, false);
        fo[3 * f] = a.s; fo[3 * f + 1] = a.lo; fo[3 * f + 2] = a.up; fk[3 * f] = b.s; fk[3 * f + 1] = b.lo; fk[3 * f + 2] = b.up;
    });
    fastScalarBoundary(Momega, omega, dO); fastScalarBoundary(Mk, k, dK);
}
// Diagonal, source and relaxation; sources(cell, implicit, explicit) adds the volume terms per unit volume
// WALL: the omega values of wall-function cells are held (constrainOmegaWallCells)
template <bool WALL, class S>
void Simple::fastScalarCells(Matrix& M, Field& F, bool bounded, double alpha, const SolverCtl& ctl, const float* fc, const DdtTerm& dt_, S sources)
{
    const DdtTerm dt = dt_;
    DM mm = m; const FastView v = fast->view();
    const double *ph = phi, *up = M.upper, *lo = M.lower, *ic = M.ic, *bc = M.bc, *x = F.in; double *dg = M.diag, *src = M.source;
    float *o = fast->o, *iD = fast->iD; double *fd = fast->d, *fb = fast->b; const int8_t* wall = fast->omegaWall; const bool dbl = !fastSmootherFits(ctl);
    forEach(m.nC, [=] __device__(long c) {
        double row = 0, out = 0, off = 0, phb = 0, icAbs = 0, icSum = 0, bcSum = 0, held = 0; float s = 0; const bool hold = WALL && wall[c];
        for (int k = mm.cfs[c]; k < mm.cfs[c + 1]; ++k) {
            const int e = v.nb[k], f = v.fs[k] >> 1; const bool isN = v.fs[k] & 1;
            if (e < 0) { phb += ph[f]; icAbs += fabs(ic[~e]); icSum += ic[~e]; bcSum += bc[~e]; o[k] = 0; continue; }
            const float* ff = fc + 3 * size_t(f); const double a = dbl ? (isN ? lo[f] : up[f]) : double(ff[isN ? 1 : 2]); row += a; off += fabs(a);
            if (!bounded) out += isN ? -ph[f] : ph[f];
            if (isN) s -= ff[0]; else s += ff[0];
            if (WALL) { const int j = e & (FastView::CYC - 1); if (hold || wall[j]) { if (!hold) held += a * x[j]; o[k] = 0; continue; } }
            o[k] = float(a);
        }
        double sp = 0, su = 0; sources(c, sp, su); sp += dt.c; su += dt.source(c);
        const double V = mm.V[c], D0 = (bounded ? -row - phb : -row + out) + V * sp; double D = D0;
        if (alpha > 0) D = fmax(fabs(D0 + icAbs), off) / alpha - icSum;
        double t = double(s) + V * su + (D - D0) * x[c];
        if (dbl) { dg[c] = D; src[c] = t; }
        if (hold) { t = D * x[c]; icSum = bcSum = 0; }
        fd[c] = D + icSum; iD[c] = float(1.0 / (D + icSum)); fb[c] = t + bcSum - held;
    });
}

// solve the scalar system left by fastScalarCells()
void Simple::fastScalarSolve(Matrix& M, Field& F, const SolverCtl& ctl, const char* name)
{
    if (fastSmootherFits(ctl)) { fastSmooth<1>(F, ctl, &name); return; }
    if (&F == &omega) constrainOmegaWallCells(M);
    fastSolve(M, M.source, nullptr, F, 0, ctl, false, name);
}

void Simple::fastOmega()
{
    const FastSST s = fastSST(sst());
    const double *oi = omega.in, *f1 = F1, *f23 = F23, *s2 = S2, *dv = divU, *cdk = CDk; double* gn = GbyNu0; const float omInf = float(cfg.omegaInf);
    // grad(omega) is that of the blending functions
    if (!pairedKOmega()) fastScalarFaces(Momega, omega, fast->gO, false, cfg.omegaLinearUpwind, forThisCorrector(cfg.solOmega, cfg.solOmegaFinal), SSTDiffusivity{F1, F1b, nut.in, nut.b, s.aO1, s.aO2, s.nu});
    fastScalarCells<true>(Momega, omega, cfg.boundedOmega, forThisCorrector(cfg.relaxOmega, cfg.relaxOmegaFinal), forThisCorrector(cfg.solOmega, cfg.solOmegaFinal), fast->fc, ddtTerm(om0, om00, om000), [=] __device__(long c, double& sp, double& su) {
        const float F = float(f1[c]), om = float(oi[c]);
        const float gb = fminf(float(gn[c]), (s.c1 / s.a1) * s.bs * om * fmaxf(s.a1 * om, s.bb1 * float(f23[c]) * sqrtf(float(s2[c]))));
        const float gam = F * (s.g1 - s.g2) + s.g2, bet = F * (s.b1 - s.b2) + s.b2;
        const float x = (2.0f / 3.0f) * gam * float(dv[c]), z = (F - 1.0f) * float(cdk[c]) / om;
        sp = fmaxf(x, 0.0f) + bet * om + fmaxf(z, 0.0f);
        su = gam * gb - fminf(x, 0.0f) * om - fminf(z, 0.0f) * om + bet * (omInf * omInf);
    });
    fastScalarSolve(Momega, omega, forThisCorrector(cfg.solOmega, cfg.solOmegaFinal), "omega");
    evaluateBCs(omega);
    bound(omega, cfg.omegaMin);
}

void Simple::fastK()
{
    const FastSST s = fastSST(sst());
    const double *ki = k.in, *oi = omega.in, *dv = divU, *Gp = G, *gi = gam.in, *pk = Pklim; const float bOK = float(cfg.betaStar * cfg.omegaInf * cfg.kInf);
    if (!pairedKOmega()) fastScalarFaces(Mk, k, fast->g1, false, cfg.kLinearUpwind, forThisCorrector(cfg.solK, cfg.solKFinal), SSTDiffusivity{F1, F1b, nut.in, nut.b, s.aK1, s.aK2, s.nu});
    fastScalarCells<false>(Mk, k, cfg.boundedK, forThisCorrector(cfg.relaxK, cfg.relaxKFinal), forThisCorrector(cfg.solK, cfg.solKFinal), pairedKOmega() ? fast->fk.p : fast->fc.p, ddtTerm(k0, k00, k000), [=] __device__(long c, double& sp, double& su) {
        const float kk = float(ki[c]), om = float(oi[c]), gm = float(gi[c]), x = (2.0f / 3.0f) * float(dv[c]);
        sp = fmaxf(x, 0.0f) + fmaxf(gm, 0.1f) * s.bs * om;
        su = gm * fminf(float(Gp[c]), s.c1 * s.bs * kk * om) - fminf(x, 0.0f) * kk + bOK + float(pk[c]);
    });
    fastScalarSolve(Mk, k, forThisCorrector(cfg.solK, cfg.solKFinal), "k");
    evaluateBCs(k);
    bound(k, cfg.kMin);
}

// see gammaEquation
void Simple::fastGamma()
{
    DM mm = m; FastData& D = *fast; const FastView v = D.view(); const int nC = m.nC, nB = m.nB, nI = m.nI;
    const V3 rot = cfg.Omega, origin = cfg.origin;
    if (urel.in.n == 0) { urel.alloc(3, nC, nB); un.alloc(1, nC, nB); std::vector<int8_t> kd(nB, BC_CALC); urel.kind.upload(kd); un.kind.upload(kd); }
    urel.gs = un.gs = cfg.gradDefault;
    const float *n = D.nw, *nbn = D.nwb;
    {   // velocity in the rotating frame and its wall-normal component
        double *ri = urel.in, *rb = urel.b, *wi = un.in, *wb = un.b; const double *ui = U.in, *ub = U.b;
        forEach(nC, [=] __device__(long c) {
            V3 u = at(ui, nC, c); if (mm.zone[c]) u = sub(u, cross(rot, sub(mm.cellCentre(c), origin)));
            double s = 0; for (int q = 0; q < 3; ++q) { ri[size_t(q) * nC + c] = u[q]; s += double(n[3 * c + q]) * u[q]; } wi[c] = s;
        });
        forEach(nB, [=] __device__(long j) {
            const bool inc = mm.mrfFace[nI + j] == 1; double s = 0;
            for (int q = 0; q < 3; ++q) { const double u = inc ? 0.0 : ub[q * nB + j]; rb[q * nB + j] = u; s += double(nbn[3 * j + q]) * u; } wb[j] = s;
        });
    }
    // gradients: urel into a work array of 9 per cell, un and gammaInt
    float *gr = (float*)wk1.p, *grb = (float*)fTmp3.p, *gu = D.gO, *gg = D.g1;
    fastGrad(urel, gr, grb);
    updateMixedVF(gam);
    fastGradPair(un, gu, D.gOb, gam, gg, D.g1b);
    // onset functions: Pc, Ec and the P_k limiter's factor
    float *Pc = (float*)wk3.p, *Ec = (float*)wk4.p, *Lm = (float*)wk2.p;
    {
        const float nu = float(cfg.nu), C1 = float(cfg.CPG1), L1 = float(cfg.CPG1lim), C2 = float(cfg.CPG2), C3 = float(cfg.CPG3), L2 = float(cfg.CPG2lim), T1 = float(cfg.CTU1), T2 = float(cfg.CTU2),
                    T3 = float(cfg.CTU3), Fl = float(cfg.Flength), ca2 = float(cfg.ca2), ReL = float(cfg.ReThetacLim), Ck = float(cfg.Ck), CS = float(cfg.CSEP);
        const double *ki = k.in, *oi = omega.in, *yi = yF.in, *ni = nut.in;
        forEach(nC, [=] __device__(long c) {
            const float* t = gr + 9 * c; const float S = sqrtf(symm2(t));
            const float a = t[1] - t[3], b = t[2] - t[6], d = t[5] - t[7], Om = sqrtf(a * a + b * b + d * d);   // sqrt(2)*|skew|
            const float y = float(yi[c]), kk = float(ki[c]), om = float(oi[c]), dV = n[3 * c] * gu[3 * c] + n[3 * c + 1] * gu[3 * c + 1] + n[3 * c + 2] * gu[3 * c + 2];
            const float lambda = fmaxf(fminf(-7.57e-3f * dV * (y * y) / nu + 0.0128f, 1.0f), -1.0f);
            const float TuL = fminf(100 * sqrtf(2.0f / 3.0f * kk) / (om * y), 100.0f);
            const float f = lambda >= 0 ? fminf(1 + C1 * lambda, L1) : fminf(1 + C2 * lambda + C3 * fminf(lambda + 0.0681f, 0.0f), L2);
            const float ReT = T1 + T2 * expf(-T3 * TuL * fmaxf(f, 0.0f)), Rev = (y * y) * S / nu, RT = kk / (nu * om), r3 = RT / 3.5f;
            const float Fon = fmaxf(fminf(Rev / (2.2f * ReT), 2.0f) - fmaxf(1 - r3 * r3 * r3, 0.0f), 0.0f);
            const float r2 = fminf(RT / 2.0f, 1e4f), r4 = (r2 * r2) * (r2 * r2);
            Pc[c] = Fl * S * Fon; Ec[c] = ca2 * Om * expf(-r4);
            Lm[c] = 5 * Ck * fminf(fmaxf(Rev / (2.2f * ReL) - 1, 0.0f), 3.0f) * fmaxf(3 * CS * nu - float(ni[c]), 0.0f) * S * Om;
        });
    }
    const double* gi = gam.in;
    const double *ni = nut.in, *nb = nut.b; const float nu = float(cfg.nu), sg = float(cfg.sigmaGamma), ce2 = float(cfg.ce2);
    fastScalarFaces(Mgam, gam, gg, true, false, forThisCorrector(cfg.solGamma, cfg.solGammaFinal), [=] __device__(int c) { return nu + float(c >= 0 ? ni[c] : nb[~c]) / sg; });
    fastScalarCells<false>(Mgam, gam, cfg.boundedGamma, forThisCorrector(cfg.relaxGamma, cfg.relaxGammaFinal), forThisCorrector(cfg.solGamma, cfg.solGammaFinal), fast->fc, ddtTerm(ga0, ga00, ga000), [=] __device__(long c, double& sp, double& su) {
        const float g0 = float(gi[c]); su = (Pc[c] + Ec[c]) * g0; sp = (Pc[c] + ce2 * Ec[c]) * g0; });
    fastScalarSolve(Mgam, gam, forThisCorrector(cfg.solGamma, cfg.solGammaFinal), "gammaInt");
    evaluateBCs(gam);
    bound(gam, 0.0);
    double *g2 = gam.in, *pk = Pklim;
    forEach(nC, [=] __device__(long c) { const double x = fmin(g2[c], 1.0); g2[c] = x; const float q = float(x); pk[c] = Lm[c] * fmaxf(q - 0.2f, 0.0f) * (1 - q); });
    evaluateBCs(gam);
}

} // namespace gf
