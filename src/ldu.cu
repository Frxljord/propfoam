// ldu.cu: see ldu.cuh
#include "ldu.cuh"

#include <cuda/atomic>
#include <algorithm>
#include <stdexcept>

namespace gf {

// ===================================================================== addressing
static std::vector<int> levelOrder(const std::vector<int>& level, int nLevels, std::vector<int>& start)
{
    start.assign(nLevels + 1, 0);
    std::vector<int> order(level.size());
    for (int v : level) ++start[v + 1];
    for (int i = 0; i < nLevels; ++i) start[i + 1] += start[i];
    std::vector<int> fill(start.begin(), start.end() - 1);
    for (size_t c = 0; c < level.size(); ++c) order[fill[level[c]]++] = int(c);  // stable: ascending cell in level
    return order;
}

void LduAddr::build(int nCells, const std::vector<int>& lower, const std::vector<int>& upper)
{
    n = nCells; nF = int(lower.size());
    for (int f = 1; f < nF; ++f)
        if (lower[f] < lower[f - 1]) throw std::runtime_error("LduAddr: faces not in upper-triangular (owner-sorted) order");
    std::vector<int> ownS(n + 1, 0), loS(n + 1, 0), loF(nF);
    for (int f = 0; f < nF; ++f) { ++ownS[lower[f] + 1]; ++loS[upper[f] + 1]; }
    for (int c = 0; c < n; ++c) { ownS[c + 1] += ownS[c]; loS[c + 1] += loS[c]; }
    { std::vector<int> fill(loS.begin(), loS.end() - 1); for (int f = 0; f < nF; ++f) loF[fill[upper[f]]++] = f; }
    // dependency levels: forward (via lower neighbours, faces ascending), backward (via upper neighbours)
    std::vector<int> fl(n, 0), bl(n, 0);
    for (int f = 0; f < nF; ++f) fl[upper[f]] = std::max(fl[upper[f]], fl[lower[f]] + 1);
    for (int f = nF - 1; f >= 0; --f) bl[lower[f]] = std::max(bl[lower[f]], bl[upper[f]] + 1);
    nFwdLevels = n ? *std::max_element(fl.begin(), fl.end()) + 1 : 0;
    nBwdLevels = n ? *std::max_element(bl.begin(), bl.end()) + 1 : 0;
    l.upload(lower); u.upload(upper); ownStart.upload(ownS); loStart.upload(loS); loFace.upload(loF);
    fwdOrder.upload(levelOrder(fl, nFwdLevels, fwdLevelStart)); bwdOrder.upload(levelOrder(bl, nBwdLevels, bwdLevelStart));
    maxFwdWidth = maxBwdWidth = 0;
    for (int k = 0; k < nFwdLevels; ++k) maxFwdWidth = std::max(maxFwdWidth, fwdLevelStart[k + 1] - fwdLevelStart[k]);
    for (int k = 0; k < nBwdLevels; ++k) maxBwdWidth = std::max(maxBwdWidth, bwdLevelStart[k + 1] - bwdLevelStart[k]);
    dFwdLevelStart.upload(fwdLevelStart); dBwdLevelStart.upload(bwdLevelStart);
    // greedy colouring in cell order
    std::vector<int> col(n, -1); std::vector<long> used;  // used[k] = last cell that saw colour k
    int nCol = 0;
    for (int cc = 0; cc < n; ++cc) {
        auto mark = [&](int nb) { const int k = col[nb]; if (k >= 0) used[k] = cc; };
        for (int k = loS[cc]; k < loS[cc + 1]; ++k) mark(lower[loF[k]]);
        for (int f = ownS[cc]; f < ownS[cc + 1]; ++f) mark(upper[f]);
        int k = 0; while (k < nCol && used[k] == cc) ++k;
        if (k == nCol) { ++nCol; used.push_back(-1); }
        col[cc] = k;
    }
    colour.upload(col); colourOrder.upload(levelOrder(col, nCol, colourStart));
}

// ===================================================================== wavefront
Wavefront& WF() { static Wavefront w; return w; }

template<class F>
__global__ void kLevel(int s, int e, const int* order, F f)
{
    const int i = s + blockIdx.x * blockDim.x + threadIdx.x;
    if (i < e) f(order[i]);
}

// one block walks all levels; __syncthreads() orders the levels (block-scope visibility suffices)
template<class F>
__global__ void kBlockWave(int nLevels, const int* start, const int* order, F f)
{
    for (int L = 0; L < nLevels; ++L) {
        for (int i = start[L] + threadIdx.x; i < start[L + 1]; i += blockDim.x) f(order[i]);
        if (blockDim.x == warpSize) __syncwarp();
        else __syncthreads();
    }
}

// Exact sweeps run level by level (cells of one level are independent). Small coarse-level graphs walk
// all levels inside one block (no launch per level); large ones launch one grid per level.
template<bool FWD, class F>
void Wavefront::run(const LduAddr& a, F f)
{
    if (a.n == 0) return;
    static const int blockMax = getenv("GF_WAVE_BLOCKMAX") ? std::atoi(getenv("GF_WAVE_BLOCKMAX")) : 32768;
    // A 1024-thread block spends most of its time at barriers on narrow coarse
    // levels. Cap at 256, and use fewer warps when the widest level allows it.
    static const int threadCap = [] {
        const char* v = getenv("GF_WAVE_THREADS");
        const int t = v ? std::atoi(v) : 256;
        if (t < 32 || t > 1024 || (t & (t - 1)))
            throw std::runtime_error("GF_WAVE_THREADS must be a power of two in [32, 1024]");
        return t;
    }();
    const int* ord = FWD ? a.fwdOrder.p : a.bwdOrder.p;
    if (a.n <= blockMax) {
        const int width = FWD ? a.maxFwdWidth : a.maxBwdWidth;
        int threads = 32;
        while (threads < threadCap && threads < width) threads *= 2;
        kBlockWave<<<1, threads, 0, curStream()>>>(FWD ? a.nFwdLevels : a.nBwdLevels, FWD ? a.dFwdLevelStart.p : a.dBwdLevelStart.p, ord, f);
    } else {
        const auto& st = FWD ? a.fwdLevelStart : a.bwdLevelStart;
        for (size_t L = 0; L + 1 < st.size(); ++L) kLevel<<<nblk(st[L + 1] - st[L]), TPB, 0, curStream()>>>(st[L], st[L + 1], ord, f);
    }
    CK(cudaGetLastError());
}
template<bool FWD, class F>
void Wavefront::colours(const LduAddr& a, F f)
{
    const auto& st = a.colourStart; const int nc = int(st.size()) - 1;
    for (int i = 0; i < nc; ++i) {
        const int L = FWD ? i : nc - 1 - i;
        if (st[L + 1] > st[L]) kLevel<<<nblk(st[L + 1] - st[L]), TPB, 0, curStream()>>>(st[L], st[L + 1], a.colourOrder.p, f);
    }
    CK(cudaGetLastError());
}
template<class F> void Wavefront::forward(const LduAddr& a, F f) { run<true>(a, f); }
template<class F> void Wavefront::backward(const LduAddr& a, F f) { run<false>(a, f); }

// ===================================================================== operations
void lduAmul(const LduView& A, const double* x, double* y)
{
    forEach(A.n, [=] __device__(long c) { y[c] = lduAmulRow(A, x, int(c)); });
}
void lduResidual(const LduView& A, const double* x, const double* b, double* r)
{
    forEach(A.n, [=] __device__(long c) { r[c] = lduResidualRow(A, x, b, int(c)); });
}

// GaussSeidelSmoother / symGaussSeidelSmoother::smooth (no interfaces: serial, internal coupling only)
__device__ inline void gsCellColoured(const LduView& A, double* psi, const double* b, int c)
{
    double p = b[c];
    for (int k = A.loStart[c]; k < A.loStart[c + 1]; ++k) { const int f = A.loFace[k]; p -= A.lo[f] * psi[A.l[f]]; }
    for (int f = A.ownStart[c]; f < A.ownStart[c + 1]; ++f) p -= A.up[f] * psi[A.u[f]];
    psi[c] = p / A.d[c];
}
static void gsForward(const LduAddr& a, const LduView& A, double* psi, const double* b, double* bPrime)
{
    if (A.colour) { WF().colours<true>(a, [=] __device__(int c) { gsCellColoured(A, psi, b, c); }); return; }
    WF().forward(a, [=] __device__(int c) {
        double bp = b[c];                                            // bPrime = source; bPrime[c] -= lower*psi(new)
        for (int k = A.loStart[c]; k < A.loStart[c + 1]; ++k) { const int f = A.loFace[k]; bp -= A.lo[f] * psi[A.l[f]]; }
        bPrime[c] = bp;
        double p = bp;                                               // psii -= upper*psi(old), /= diag
        for (int f = A.ownStart[c]; f < A.ownStart[c + 1]; ++f) p -= A.up[f] * psi[A.u[f]];
        p /= A.d[c];
        psi[c] = p;
    });
}
void gaussSeidel(const LduAddr& a, const LduView& A, double* psi, const double* b, double* bPrime, int nSweeps)
{
    for (int s = 0; s < nSweeps; ++s) gsForward(a, A, psi, b, bPrime);
}
void symGaussSeidel(const LduAddr& a, const LduView& A, double* psi, const double* b, double* bPrime, int nSweeps)
{
    for (int s = 0; s < nSweeps; ++s) {
        gsForward(a, A, psi, b, bPrime);
        if (A.colour) { WF().colours<false>(a, [=] __device__(int c) { gsCellColoured(A, psi, b, c); }); continue; }
        WF().backward(a, [=] __device__(int c) {
            double p = bPrime[c];
            for (int f = A.ownStart[c]; f < A.ownStart[c + 1]; ++f) p -= A.up[f] * psi[A.u[f]];
            p /= A.d[c];
            psi[c] = p;
        });
    }
}

// DICPreconditioner::calcReciprocalD: rD = diag; rD[u] -= upper*upper/rD[l] (faces ascending); rD = 1/rD
void dicReciprocalD(const LduAddr& a, const LduView& A, double* rD)
{
    if (A.colour) {   // rD[c] = d - sum_{earlier colour nb} a^2 * rD[nb]  (rD of earlier colours already inverted)
        const int* cl = A.colour;
        WF().colours<true>(a, [=] __device__(int c) {
            double r = A.d[c]; const int me = cl[c];
            for (int k = A.loStart[c]; k < A.loStart[c + 1]; ++k) { const int f = A.loFace[k], nb = A.l[f]; if (cl[nb] < me) r -= A.up[f] * A.up[f] * rD[nb]; }
            for (int f = A.ownStart[c]; f < A.ownStart[c + 1]; ++f) { const int nb = A.u[f]; if (cl[nb] < me) r -= A.up[f] * A.up[f] * rD[nb]; }
            rD[c] = 1.0 / r;
        });
        return;
    }
    WF().forward(a, [=] __device__(int c) {
        double r = A.d[c];
        for (int k = A.loStart[c]; k < A.loStart[c + 1]; ++k) { const int f = A.loFace[k]; r -= A.up[f] * A.up[f] / rD[A.l[f]]; }
        rD[c] = r;
    });
    forEach(a.n, [=] __device__(long c) { rD[c] = 1.0 / rD[c]; });
}

// DIC forward/backward substitution on w (w[c] already = rD[c]*r[c] before the forward pass touches c)
static void dicSubstitute(const LduAddr& a, const LduView& A, const double* rD, double* w)
{
    if (A.colour) {
        const int* cl = A.colour;
        auto pass = [=] __device__(int c, bool fwd) {
            double v = w[c]; const int me = cl[c];
            for (int k = A.loStart[c]; k < A.loStart[c + 1]; ++k) { const int f = A.loFace[k], nb = A.l[f]; if (fwd ? cl[nb] < me : cl[nb] > me) v -= rD[c] * A.up[f] * w[nb]; }
            for (int f = A.ownStart[c]; f < A.ownStart[c + 1]; ++f) { const int nb = A.u[f]; if (fwd ? cl[nb] < me : cl[nb] > me) v -= rD[c] * A.up[f] * w[nb]; }
            w[c] = v;
        };
        WF().colours<true>(a, [=] __device__(int c) { pass(c, true); });
        WF().colours<false>(a, [=] __device__(int c) { pass(c, false); });
        return;
    }
    WF().forward(a, [=] __device__(int c) {
        double v = w[c];
        for (int k = A.loStart[c]; k < A.loStart[c + 1]; ++k) { const int f = A.loFace[k]; v -= rD[c] * A.up[f] * w[A.l[f]]; }
        w[c] = v;
    });
    WF().backward(a, [=] __device__(int c) {
        double v = w[c];
        for (int f = A.ownStart[c + 1] - 1; f >= A.ownStart[c]; --f) v -= rD[c] * A.up[f] * w[A.u[f]];  // faces descending
        w[c] = v;
    });
}
void dicPrecondition(const LduAddr& a, const LduView& A, const double* rD, const double* r, double* w)
{
    forEach(a.n, [=] __device__(long c) { w[c] = rD[c] * r[c]; });
    dicSubstitute(a, A, rD, w);
}
// DICSmoother::smooth
void dicSmooth(const LduAddr& a, const LduView& A, const double* rD, double* psi, const double* b, double* rA, int nSweeps)
{
    for (int s = 0; s < nSweeps; ++s) {
        forEach(a.n, [=] __device__(long c) { rA[c] = lduResidualRow(A, psi, b, int(c)) * rD[c]; });
        dicSubstitute(a, A, rD, rA);
        forEach(a.n, [=] __device__(long c) { psi[c] += rA[c]; });
    }
}

} // namespace gf
