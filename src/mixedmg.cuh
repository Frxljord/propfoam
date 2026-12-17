// mixedmg.cuh: low-precision V-cycle for the Chebyshev-smoothed GAMG (included by ofsolvers.cu only).
// The cycle solves A e = r for a correction e with FP32 vectors and arithmetic and FP32, FP16 or 8-bit matrix coefficients;
// the residual, the solution and the coarse-matrix assembly stay FP64, so the attainable accuracy is unchanged.
// Rows are scaled by the diagonal, which puts every coefficient in [-1, 0], and applied in difference form
//   (D^-1 A x)_c = sum_k o_k (x_j - x_c) + del_c x_c,   o_k = a_k/d_c,  del_c = (row sum)/d_c (formed in FP64)
// so rounding o_k acts on differences and does not perturb the constant vector.
// Column indices are 16-bit offsets from the row, with a 32-bit fallback for far neighbours.
#pragma once
#include <cuda_fp16.h>
#include <cstdint>

namespace gf {

__device__ inline float loadCoef(float v) { return v; }
__device__ inline float loadCoef(__half v) { return __half2float(v); }
// 8 bits for a coefficient in [-1, 0]: 4 bits of exponent and 4 of mantissa, 2^-16 to 0.97 within 3%, and zero
struct Coef8 { uint8_t q; };
__device__ inline float loadCoef(Coef8 v) { return v.q ? -__uint_as_float((111u << 23) + (uint32_t(v.q) << 19)) : 0.0f; }
__device__ inline void storeCoef(double v, Coef8& c)
{
    const float a = fminf(fmaxf(float(-v), 0.0f), 0.96875f);
    const int q = int(__float_as_uint(a) + (1u << 18)) - int(111u << 23);   // rounded to 4 bits of mantissa; the carry goes into the exponent
    c.q = q < (1 << 19) ? uint8_t(0) : uint8_t(min(q >> 19, 255));
}
__device__ inline void storeCoef(double v, float& c) { c = float(v); }
__device__ inline void storeCoef(double v, __half& c) { c = __double2half(v); }

// row sums of the smoother: as precise as the coefficients need
template<class C> struct RowSum { using type = __half; };
template<> struct RowSum<float> { using type = float; };
// rs[c] = rowBase[c / 32] + rowOff[c]
template<class C> struct MView { const int* rowBase; const uint16_t* rowOff; const typename RowSum<C>::type* delS; int n; const int *rs, *col; const int16_t* off; const C* o; const float *del, *d; const double* bound; };
template<class C> struct MLevel {
    DArray<int> rs, col; DArray<int16_t> off; DArray<C> o; DArray<float> a;   // a: the unscaled off-diagonals, where they are exact in FP32 (OFSolvers::coefsFitFloat)
    DArray<float> del, d, b, x, w; DArray<int> rowBase; DArray<uint16_t> rowOff; DArray<typename RowSum<C>::type> delS; int n = 0;
    MView<C> view(const double* bound) const { return {rowBase, rowOff, delS, n, rs, col, off, o, del, d, bound}; }
};
constexpr int DENSE_MAX = 192;
// levels 0 (mesh) .. K-1. The first one with at most DENSE_MAX cells (number Kd) is solved with its dense inverse and the cycle ends there;
// if there is none, Kd = K and the coarsest level is solved as in the FP64 cycle.
template<class C> struct MHier { std::vector<MLevel<C>> L; int Kd = 0; DArray<float> inv; };

// off-diagonal part of row c, split over T lanes (see laneOffDiagSum)
template<int T, class C>
__device__ inline float mixedOffDiag(const MView<C>& A, const float* x, long c, int lane, bool active)
{
    float s = 0;
    if (active) {
        const float xc = x[c];
        for (int k = A.rs[c] + lane; k < A.rs[c + 1]; k += T) {
            const int q = A.off[k], j = q != INT16_MIN ? int(c) + q : A.col[k];
            s += loadCoef(A.o[k]) * (x[j] - xc);
        }
    }
#pragma unroll
    for (int o = T / 2; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o, T);
    return s;
}
// all Chebyshev steps of one smoothing call, as kChebyFused
template<int T, class C>
__global__ void kMixedCheby(MView<C> A, ChebyWeights W, float* x, float* work, const float* b)
{
    cg::grid_group grid = cg::this_grid();
    const int gid = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x, total = A.n * T;   // 32-bit: fewer registers, more blocks at a time
    for (int s = 0; s < W.n; ++s) {
        const float* src = (s & 1) ? work : x; float* dst = (s & 1) ? x : work;
        const float wgt = float(W.w[s] / A.bound[0]);
        if constexpr (T == 1) {
            for (int c = gid; c < total; c += stride) {
                const float xc = src[c]; float r = b[c] - loadCoef(A.delS[c]) * xc;
                for (int k = A.rowBase[c >> 5] + A.rowOff[c], e = A.rowBase[(c + 1) >> 5] + A.rowOff[c + 1]; k < e; ++k) {
                    const int q = A.off[k], j = q != INT16_MIN ? c + q : A.col[k];
                    r -= loadCoef(A.o[k]) * (src[j] - xc);
                }
                dst[c] = xc + wgt * r;
            }
        } else for (int base = 0; base < total; base += stride) {
            const int g = base + gid; const bool active = g < total; const int c = active ? g / T : 0, lane = g % T;
            const float off = mixedOffDiag<T>(A, src, c, lane, active);
            if (active && lane == 0) dst[c] = src[c] + wgt * (b[c] - A.del[c] * src[c] - off);
        }
        grid.sync();
    }
}
template<class C>
void mixedSmooth(const MView<C>& A, float* x, float* work, const float* b, int degree, double ratio, int nSweeps, bool toX = true)   // toX: copy the result to x if it ends in work
{
    const int total = nSweeps * degree;
    for (int s0 = 0; s0 < total; s0 += ChebyWeights::MAX) {   // MAX is even: the iterate is back in x after each full chunk
        ChebyWeights W{}; W.n = std::min(ChebyWeights::MAX, total - s0);
        for (int s = 0; s < W.n; ++s) W.w[s] = chebyWeight(s0 + s, degree, ratio);
        withChebyLanes(A.n, [&](auto lanes) {
            constexpr int T = decltype(lanes)::value;
            static const int maxBlocks = cooperativeBlocks(kMixedCheby<T, C>);
            const int nb = int(std::min<long>(maxBlocks, (long(A.n) * T + TPB - 1) / TPB));
            MView<C> a = A;
            void* args[] = {&a, &W, &x, &work, &b};
            CK(cudaLaunchCooperativeKernel((void*)kMixedCheby<T, C>, dim3(nb), dim3(TPB), args, 0, curStream()));
        });
        if ((W.n & 1) && toX) CK(cudaMemcpyAsync(x, work, size_t(A.n) * sizeof(float), cudaMemcpyDeviceToDevice, curStream()));
    }
}
// Sliding interface on a coarse level (OFSolvers::enableSliding): the entries (cell, other) that couple the two sides, both directions,
// sorted. Rows of cells at the interface keep room for a fixed number of them, so the pattern stays when the couplings change.
struct InterfaceRows { const int *rowId = nullptr, *run = nullptr; const double* up = nullptr; };   // cell -> interface row (-1: none) -> entries
template<class C> void mixedPattern(MLevel<C>& m, const LduAddr& a, const int* pads = nullptr, int nPads = 0)   // pads: room before row c
{
    const int n = a.n; const size_t nnz = std::max<size_t>(2 * size_t(a.nF) + nPads, 1); m.n = n;
    m.rs.alloc(n + 1); m.col.alloc(nnz); m.off.alloc(nnz); m.o.alloc(nnz);
    for (auto* v : {&m.del, &m.d, &m.b, &m.x, &m.w}) v->alloc(n);
    const int *lo = a.loStart, *own = a.ownStart, *lf = a.loFace, *l = a.l, *u = a.u; int *rs = m.rs, *col = m.col; int16_t* off = m.off;
    forEach(n + 1, [=] __device__(long c) { rs[c] = lo[c] + own[c] + (pads ? pads[c] : 0); });
    m.rowBase.alloc((n >> 5) + 1); m.rowOff.alloc(n + 1); m.delS.alloc(n); int* rb = m.rowBase; uint16_t* ro = m.rowOff;
    forEach((n >> 5) + 1, [=] __device__(long i) { rb[i] = rs[i << 5]; });
    forEach(n + 1, [=] __device__(long c) { ro[c] = uint16_t(rs[c] - rs[(c >> 5) << 5]); });
    forEach(n, [=] __device__(long c) {
        int q = rs[c];
        auto put = [&](int j) { const long dl = long(j) - c; col[q] = j; off[q] = dl > INT16_MIN && dl <= INT16_MAX ? int16_t(dl) : int16_t(INT16_MIN); ++q; };
        for (int k = lo[c]; k < lo[c + 1]; ++k) put(l[lf[k]]);
        for (int f = own[c]; f < own[c + 1]; ++f) put(u[f]);
        while (q < rs[c + 1]) { col[q] = int(c); off[q] = 0; ++q; }
    });
}
// coefficients of a level and, as kChebyBounds, the Gershgorin bound of its Jacobi-preconditioned operator
template<class C>
__global__ void kMixedFill(LduView A, const int* rs, InterfaceRows I, C* o, float* af, float* del, typename RowSum<C>::type* delS, float* d, double* partial)
{
    double mx = 1.0;
    for (long c = long(blockIdx.x) * TPB + threadIdx.x; c < A.n; c += long(gridDim.x) * TPB) {
        const double di = A.d[c], iv = 1.0 / di; double s = di, g = fabs(di); int q = rs[c];
        for (int k = A.loStart[c]; k < A.loStart[c + 1]; ++k) { const double a = A.lo[A.loFace[k]]; s += a; g += fabs(a); if (af) af[q] = float(a); storeCoef(a * iv, o[q++]); }
        for (int f = A.ownStart[c]; f < A.ownStart[c + 1]; ++f) { const double a = A.up[f]; s += a; g += fabs(a); if (af) af[q] = float(a); storeCoef(a * iv, o[q++]); }
        if (I.rowId) {
            const int r = I.rowId[c];
            if (r >= 0) for (int e = I.run[r]; e < I.run[r + 1]; ++e) { const double a = I.up[e]; s += a; g += fabs(a); storeCoef(a * iv, o[q++]); }
            while (q < rs[c + 1]) storeCoef(0.0, o[q++]);
        }
        del[c] = float(s * iv); storeCoef(s * iv, delS[c]); d[c] = float(di);
        g = g / fabs(di); mx = fmax(mx, isfinite(g) && di != 0 ? g : CUDART_INF);
    }
    const double m = blockMax(mx);
    if (!threadIdx.x) partial[blockIdx.x] = m;
}
template<class C> void mixedFill(MLevel<C>& m, const LduView& A, double* bound, bool exactFloat, InterfaceRows I = {})
{
    const int nb = std::min(RED_BLOCKS, std::max(1, nblk(A.n))); double* partial = SB().part;
    kMixedFill<C><<<nb, TPB, 0, curStream()>>>(A, m.rs.p, I, m.o.p, exactFloat ? m.a.p : nullptr, m.del.p, m.delS.p, m.d.p, partial);
    kChebyBoundMax<<<1, TPB, 0, curStream()>>>(nb, partial, bound);
    CK(cudaGetLastError());
}
// FP64 product and row sum of row c from FP32-exact off-diagonals (lduAmulSumRow without the face indirection)
struct FloatRows { const int *rs, *col; const int16_t* off; const float* a; };
template<class X>
__device__ inline void floatAmulRow(const FloatRows& R, const double* d, const X* x, int c, double& ax, double& sum)
{
    double v = d[c] * x[c], s = d[c];
    for (int k = R.rs[c]; k < R.rs[c + 1]; ++k) { const int q = R.off[k], j = q != INT16_MIN ? c + q : R.col[k]; const double a = R.a[k]; v += a * x[j]; s += a; }
    ax = v; sum = s;
}
// inverse of D^-1 A of a small level by Gauss-Jordan elimination, in one block. The matrix is definite: no pivoting. A vanishing pivot (singular
// system) drops that unknown.
inline __global__ void kDenseInverse(LduView A, int nI, const int* ic, const int* io, const double* iu, float* inv)
{
    __shared__ float row[DENSE_MAX], col[DENSE_MAX];
    const int n = A.n, t = threadIdx.x, T = blockDim.x, nn = n * n;
    for (int q = t; q < nn; q += T) inv[q] = 0;
    __syncthreads();
    for (int c = t; c < n; c += T) {
        const double iv = 1.0 / A.d[c]; inv[c * n + c] = 1;
        for (int k = A.loStart[c]; k < A.loStart[c + 1]; ++k) { const int f = A.loFace[k]; inv[c * n + A.l[f]] = float(A.lo[f] * iv); }
        for (int f = A.ownStart[c]; f < A.ownStart[c + 1]; ++f) inv[c * n + A.u[f]] = float(A.up[f] * iv);
    }
    for (int e = t; e < nI; e += T) inv[ic[e] * n + io[e]] = float(iu[e] / A.d[ic[e]]);   // sliding interface
    __syncthreads();
    for (int p = 0; p < n; ++p) {
        for (int j = t; j < n; j += T) { row[j] = inv[p * n + j]; col[j] = inv[j * n + p]; }
        __syncthreads();
        const float piv = row[p], ip = fabsf(piv) > 1e-6f ? 1.0f / piv : 0.0f;
        for (int q = t; q < nn; q += T) {
            const int i = q / n, j = q - i * n;
            if (i == p) inv[q] = j == p ? ip : row[j] * ip;
            else if (j == p) inv[q] = -col[i] * ip;
            else inv[q] -= col[i] * ip * row[j];
        }
        __syncthreads();
    }
}
inline void denseInverse(const LduView& A, float* d, float* inv, int nI = 0, const int* ic = nullptr, const int* io = nullptr, const double* iu = nullptr)
{
    const double* ad = A.d; forEach(A.n, [=] __device__(long i) { d[i] = float(ad[i]); });
    kDenseInverse<<<1, 1024, 0, curStream()>>>(A, nI, ic, io, iu, inv); CK(cudaGetLastError());
}

// as gamgScale: x = sf x + (b - sf D^-1 A x), sf = (x . D b)/(x . A x)
template<class C> void mixedScale(const MView<C>& A, float* x, float* w, const float* b, double* sc)
{
    devSum<2>(A.n, [=] __device__(long c, double* a) {
        const float ax = A.del[c] * x[c] + mixedOffDiag<1>(A, x, c, 0, true), xd = x[c] * A.d[c];
        w[c] = ax; a[0] += double(xd * b[c]); a[1] += double(xd * ax);
    }, sc);
    forEach(A.n, [=] __device__(long c) {
        const double s1 = sc[1]; const float sf = float(sc[0] / (s1 >= 0 ? s1 + VSMALL : s1 - VSMALL));
        x[c] = sf * x[c] + (b[c] - sf * w[c]);
    });
}

// one V-cycle for A e = res, psi += e (psi nullptr: e is left in the solution of level 0)
template<class C, class X>
void mixedCycle(const LduView& A, GamgHierarchy& H, MHier<C>& mh, const double* fineBound, const SolverCtl& ctl, const X* res, double* psi, double* sc)
{
    auto &L = H.L; auto& M = mh.L; const int K = mh.Kd; const bool dense = K < int(L.size()) - 1;
    auto mv = [&](int k) { return M[k].view(k ? (const double*)L[k].chebyBound.p : fineBound); };
    { float* rb = M[0].b; const double* dd = A.d; forEach(A.n, [=] __device__(long i) { rb[i] = float(res[i] / dd[i]); }); }
    for (int k = 1; k <= K; ++k) {
        const int *gcS = L[k].gcS, *gc = L[k].gc; const float *fb = M[k - 1].b, *fd = M[k - 1].d;
        if (k < K || dense) {
            float* cb = M[k].b; const float* cd = M[k].d;
            forEach(L[k].addr.n, [=] __device__(long i) { float s = 0; for (int q = gcS[i]; q < gcS[i + 1]; ++q) s += fb[gc[q]] * fd[gc[q]]; cb[i] = s / cd[i]; });
        } else {
            double* cs = L[k].src;
            forEach(L[k].addr.n, [=] __device__(long i) { double s = 0; for (int q = gcS[i]; q < gcS[i + 1]; ++q) s += double(fb[gc[q]]) * double(fd[gc[q]]); cs[i] = s; });
        }
    }
    if (dense) {
        const int n = M[K].n; const float *inv = mh.inv, *b = M[K].b; float* x = M[K].x;
        forEach(n, [=] __device__(long i) { float s = 0; for (int j = 0; j < n; ++j) s += inv[i * n + j] * b[j]; x[i] = s; });
    } else launchCoarsest(H, ctl);
    for (int k = K - 1; k >= 0; --k) {
        const bool scale = k < K - 1 && !ctl.cycleCG;   // conjugate gradients find the step length themselves
        const int sweeps = k ? std::min(ctl.nPostSweeps + ctl.postSweepsLevelMultiplier * (k - 1), ctl.maxPostSweeps) : ctl.nFinestSweeps, steps = sweeps * ctl.chebyDegree;
        const bool odd = !scale && (steps & 1) && steps <= ChebyWeights::MAX;   // start in the work array, so that the result is in x without a copy
        const int* mp = L[k + 1].map; float *x = odd ? M[k].w : M[k].x, *w = odd ? M[k].x : M[k].w;
        if (k + 1 == K && !dense) { const double* cc = L[K].corr; forEach(M[k].n, [=] __device__(long i) { x[i] = float(cc[mp[i]]); }); }
        else { const float* cc = M[k + 1].x; forEach(M[k].n, [=] __device__(long i) { x[i] = cc[mp[i]]; }); }
        if (scale) mixedScale(mv(k), x, M[k].w.p, M[k].b.p, sc);
        mixedSmooth(mv(k), x, w, M[k].b.p, ctl.chebyDegree, ctl.chebyRatio, sweeps, !odd);
    }
    const float* e = M[0].x; if (psi) forEach(A.n, [=] __device__(long i) { psi[i] += double(e[i]); });
}

} // namespace gf
