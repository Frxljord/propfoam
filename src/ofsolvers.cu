// ofsolvers.cu: see ofsolvers.cuh
#include "ofsolvers.cuh"
#include "mesh.hpp"
#include <math_constants.h>

#include <cooperative_groups.h>
#include <cmath>
#include <stdexcept>

namespace gf {

// Richardson weights of one smoothing call (kernel parameter, so no device memory and no host copy in graphs)
struct ChebyWeights { static constexpr int MAX = 32; double w[MAX]; int n; };

static constexpr double SMALL_ = 1e-20;    // solverPerformance::small_
static constexpr double VSMALL_ = 1e-300;  // VSMALL
static constexpr double GREAT_ = 1e15;     // GREAT

// ===================================================================== GAMG hierarchy (host build)
struct GLevel {                       // coarse level k >= 1 (OpenFOAM matrixLevels_[k-1])
    LduAddr addr;
    DArray<int> map;                  // restrictAddressing of the finer level (finer cell -> cell here)
    DArray<int> gcS, gc, giS, gi, gfS, gf;  // gathers from the finer level: cells, internal faces, faces
    DArray<double> d, up, rD, corr, src, bPrime, rA, Acf, chebyBound;
    DArray<int> chebyNb; DArray<double> chebyCoef;   // lower-face cache for the Chebyshev smoother (see LduView)
};
struct GamgHierarchy {
    int nCalls = 0;                   // pairGAMGAgglomeration::agglomerate calls (each toggles forward_)
    std::vector<GLevel> L;            // L[0] unused (finest = mesh)
    DArray<double> coarsestWork;
};

namespace {
struct HostAddr { int n = 0; std::vector<int> l, u; };

// pairGAMGAgglomeration::agglomerate(nCoarseCells, addr, faceWeights), serial build (tol = 0, no OpenMP)
int pairAgglomerate(const HostAddr& a, const std::vector<double>& w, bool forward, std::vector<int>& map)
{
    const int n = a.n, nF = int(a.l.size());
    std::vector<int> off(n + 1, 0), cf(2 * size_t(nF));
    {
        std::vector<int> nn(n, 0);
        for (int f = 0; f < nF; ++f) nn[a.u[f]]++;
        for (int f = 0; f < nF; ++f) nn[a.l[f]]++;
        for (int c = 0; c < n; ++c) off[c + 1] = off[c] + nn[c];
        std::fill(nn.begin(), nn.end(), 0);
        for (int f = 0; f < nF; ++f) { cf[off[a.u[f]] + nn[a.u[f]]] = f; nn[a.u[f]]++; }
        for (int f = 0; f < nF; ++f) { cf[off[a.l[f]] + nn[a.l[f]]] = f; nn[a.l[f]]++; }
    }
    map.assign(n, -1);
    int nC = 0;
    for (int ci = 0; ci < n; ++ci) {
        const int c = forward ? ci : n - ci - 1;
        if (map[c] >= 0) continue;
        int match = -1; double maxW = -GREAT_;
        for (int k = off[c]; k < off[c + 1]; ++k) {
            const int f = cf[k];
            if (map[a.u[f]] < 0 && map[a.l[f]] < 0 && w[f] > maxW * (1.0 + 0.0)) { match = f; maxW = w[f]; }
        }
        if (match >= 0) { map[a.u[match]] = nC; map[a.l[match]] = nC; ++nC; }
        else {
            int cm = -1; double cmax = -GREAT_;
            for (int k = off[c]; k < off[c + 1]; ++k) { const int f = cf[k]; if (w[f] > cmax * (1.0 + 0.0)) { cm = f; cmax = w[f]; } }
            if (cm >= 0) map[c] = std::max(map[a.u[cm]], map[a.l[cm]]);
        }
    }
    for (int ci = 0; ci < n; ++ci) { const int c = forward ? ci : n - ci - 1; if (map[c] < 0) map[c] = nC++; }
    if (!forward) { --nC; for (int c = 0; c < n; ++c) map[c] = nC - map[c]; ++nC; }
    return nC;
}

// GAMGAgglomeration::agglomerateLduAddressing: coarse faces numbered per coarse owner in first-appearance order
HostAddr agglomerateAddr(const HostAddr& a, const std::vector<int>& map, int nC, std::vector<int>& faceRestrict)
{
    const int nF = int(a.l.size());
    std::vector<std::vector<int>> ccFaces(nC);   // initial coarse face ids per coarse owner
    std::vector<int> initNei; initNei.reserve(nF);
    faceRestrict.assign(nF, 0);
    for (int f = 0; f < nF; ++f) {
        const int ru = map[a.u[f]], rl = map[a.l[f]];
        if (ru == rl) { faceRestrict[f] = -(ru + 1); continue; }
        const int cOwn = std::min(ru, rl), cNei = std::max(ru, rl);
        int found = -1;
        for (int id : ccFaces[cOwn]) if (initNei[id] == cNei) { found = id; break; }
        if (found < 0) { found = int(initNei.size()); initNei.push_back(cNei); ccFaces[cOwn].push_back(found); }
        faceRestrict[f] = found;
    }
    HostAddr c; c.n = nC;
    std::vector<int> faceMap(initNei.size());
    for (int o = 0; o < nC; ++o) for (int id : ccFaces[o]) { faceMap[id] = int(c.l.size()); c.l.push_back(o); c.u.push_back(initNei[id]); }
    for (int f = 0; f < nF; ++f) if (faceRestrict[f] >= 0) faceRestrict[f] = faceMap[faceRestrict[f]];
    return c;
}

std::vector<int> gatherCSR(int nRows, const std::vector<int>& rowOf, std::vector<int>& items)
{
    std::vector<int> s(nRows + 1, 0);
    for (int r : rowOf) if (r >= 0) ++s[r + 1];
    for (int i = 0; i < nRows; ++i) s[i + 1] += s[i];
    items.assign(s[nRows], 0);
    std::vector<int> fill(s.begin(), s.end() - 1);
    for (size_t i = 0; i < rowOf.size(); ++i) if (rowOf[i] >= 0) items[fill[rowOf[i]]++] = int(i);  // ascending
    return s;
}
} // namespace

static std::unique_ptr<GamgHierarchy> buildHierarchy(const Mesh& m, const SolverCtl& ctl, bool forward)
{
    if (ctl.agglomerator != "faceAreaPair") throw std::runtime_error("GAMG: only agglomerator faceAreaPair is supported");
    if (ctl.mergeLevels != 1) throw std::runtime_error("GAMG: only mergeLevels 1 is supported");
    auto H = std::make_unique<GamgHierarchy>();
    HostAddr fine; fine.n = m.nCells;
    fine.l.assign(m.owner.begin(), m.owner.begin() + m.nInternalFaces);
    fine.u.assign(m.neighbour.begin(), m.neighbour.end());
    // faceAreaPairGAMGAgglomeration (requiresUpdate(): updateInterval 1 -> perturbed weights)
    // mag(cmptMultiply(Sf/sqrt(magSf), vector(1, 1.01, 1.02)))
    std::vector<double> w(m.nInternalFaces);
    const size_t NF = size_t(m.nFaces);
    for (int f = 0; f < m.nInternalFaces; ++f) {
        const double s = std::sqrt(m.magSf[f]);
        const double x = (m.Sf[f] / s) * 1.0, y = (m.Sf[NF + f] / s) * 1.01, z = (m.Sf[2 * NF + f] / s) * 1.02;
        w[f] = std::sqrt(x * x + y * y + z * z);
    }
    H->L.emplace_back();
    const int maxLevels = 50;
    int nCreated = 0;
    while (nCreated < maxLevels - 1) {
        std::vector<int> map;
        const int nC = pairAgglomerate(fine, w, forward, map);
        forward = !forward; ++H->nCalls;
        if (nC < ctl.nCellsInCoarsestLevel || !(nC < fine.n)) break;     // continueAgglomerating (1 processor)
        std::vector<int> faceRestrict;
        HostAddr coarse = agglomerateAddr(fine, map, nC, faceRestrict);
        // restrictFaceField(weights)
        std::vector<double> cw(coarse.l.size(), 0.0);
        for (size_t f = 0; f < faceRestrict.size(); ++f) if (faceRestrict[f] >= 0) cw[faceRestrict[f]] += w[f];
        // device level
        H->L.emplace_back();
        GLevel& g = H->L.back();
        g.addr.build(nC, coarse.l, coarse.u);
        g.map.upload(map);
        std::vector<int> items, internalOf(faceRestrict.size()), faceOf(faceRestrict.size());
        for (size_t f = 0; f < faceRestrict.size(); ++f) { internalOf[f] = faceRestrict[f] < 0 ? -1 - faceRestrict[f] : -1; faceOf[f] = faceRestrict[f]; }
        g.gcS.upload(gatherCSR(nC, map, items)); g.gc.upload(items);
        g.giS.upload(gatherCSR(nC, internalOf, items)); g.gi.upload(items);
        g.gfS.upload(gatherCSR(int(coarse.l.size()), faceOf, items)); g.gf.upload(items);
        for (auto* a : {&g.d, &g.rD, &g.corr, &g.src, &g.bPrime, &g.rA, &g.Acf}) a->alloc(nC);
        g.up.alloc(std::max<size_t>(coarse.l.size(), 1));
        g.chebyBound.alloc(1);
        g.chebyNb.alloc(std::max<size_t>(coarse.l.size(), 1)); g.chebyCoef.alloc(std::max<size_t>(coarse.l.size(), 1));
        fine = std::move(coarse); w = std::move(cw);
        ++nCreated;
    }
    if (H->L.size() < 2) throw std::runtime_error("GAMG: mesh too small to agglomerate");
    H->coarsestWork.alloc(8 * size_t(H->L.back().addr.n) + 8);
    return H;
}

// ===================================================================== OFSolvers
OFSolvers::OFSolvers(const Mesh& m) : mesh(m)
{
    a0.build(m.nCells, std::vector<int>(m.owner.begin(), m.owner.begin() + m.nInternalFaces), m.neighbour);
    for (auto* a : {&Apsi, &r, &bPrime, &rA, &rD, &wA, &pA}) a->alloc(m.nCells);
    scal.alloc(8);
    chebyBound.alloc(1);
}
OFSolvers::OFSolvers(const Mesh& m, LduAddr&& addressing) : mesh(m), a0(std::move(addressing))
{
    for (auto* a : {&Apsi, &r, &bPrime, &rA, &rD, &wA, &pA}) a->alloc(m.nCells);
    scal.alloc(8);
    chebyBound.alloc(1);
}
OFSolvers::~OFSolvers() = default;
void OFSolvers::rebind(LduAddr& addressing)
{
    solveGraphs.clear();
    std::swap(a0, addressing);
    H[0].reset(); H[1].reset();
    preparedDirections = 0; gamgCachedBuilt = false;
}

// Gershgorin bound for the Jacobi-preconditioned operator. The absolute
// diagonal handles both positive and negative definite Laplacian conventions.
__global__ void kChebyBounds(LduView A, double* invD, double* partial)
{
    __shared__ double sh[TPB];
    double mx = 1.0;
    for (long c = long(blockIdx.x) * TPB + threadIdx.x; c < A.n; c += long(gridDim.x) * TPB) {
        const double d = A.d[c];
        invD[c] = 1.0 / d;
        double s = fabs(d);
        for (int k = A.loStart[c]; k < A.loStart[c + 1]; ++k) s += fabs(A.lo[A.loFace[k]]);
        for (int f = A.ownStart[c]; f < A.ownStart[c + 1]; ++f) s += fabs(A.up[f]);
        const double v = s / fabs(d);
        mx = fmax(mx, isfinite(v) && d != 0 ? v : CUDART_INF);
    }
    sh[threadIdx.x] = mx;
    __syncthreads();
    for (int s = TPB / 2; s; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] = fmax(sh[threadIdx.x], sh[threadIdx.x + s]);
        __syncthreads();
    }
    if (!threadIdx.x) partial[blockIdx.x] = sh[0];
}
__global__ void kChebyBoundMax(int n, const double* partial, double* bound)
{
    __shared__ double sh[TPB];
    double mx = 1.0;
    for (int i = threadIdx.x; i < n; i += TPB) mx = fmax(mx, partial[i]);
    sh[threadIdx.x] = mx;
    __syncthreads();
    for (int s = TPB / 2; s; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] = fmax(sh[threadIdx.x], sh[threadIdx.x + s]);
        __syncthreads();
    }
    if (!threadIdx.x) bound[0] = 1.05 * sh[0];
}
void prepareChebyshev(const LduView& A, double* invD, double* bound, int* loNb, double* loCoef)
{
    const int nb = std::min(RED_BLOCKS, std::max(1, nblk(A.n)));
    double* partial = SB().part;
    kChebyBounds<<<nb, TPB, 0, curStream()>>>(A, invD, partial);
    kChebyBoundMax<<<1, TPB, 0, curStream()>>>(nb, partial, bound);
    CK(cudaGetLastError());
    // lower-face cache of the current coefficients (rebuilt whenever the matrix changes, like invD / bound)
    forEach(A.nF, [=] __device__(long k) { const int f = A.loFace[k]; loNb[k] = A.l[f]; loCoef[k] = A.lo[f]; });
}
// Coarse GAMG levels have few rows with many faces each: one thread per row leaves the GPU latency bound. Use T
// lanes per row (T | 32) with a shuffle reduction. T == 1 keeps the exact serial row order.
template <int T>
__global__ void kChebyStepVec(LduView A, const double* invD, const double* bound, double weight,
                              const double* xs, double* xd, const double* b)
{
    const long gid = long(blockIdx.x) * blockDim.x + threadIdx.x;
    const long c = gid / T;
    const int lane = int(gid % T);
    const bool active = c < A.n;
    double s = 0.0;
    if (active) {
        for (int k = A.loStart[c] + lane; k < A.loStart[c + 1]; k += T) { const int f = A.loFace[k]; s += A.lo[f] * xs[A.l[f]]; }
        for (int f = A.ownStart[c] + lane; f < A.ownStart[c + 1]; f += T) s += A.up[f] * xs[A.u[f]];
    }
#pragma unroll
    for (int o = T / 2; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o, T);
    if (active && lane == 0) {
        const double t = invD[c] * ((b[c] - A.d[c] * xs[c]) - s);
        xd[c] = xs[c] + (weight / bound[0]) * t;
    }
}
// Lanes per row from the level size: aim for >= ~8k threads (tuned on ser050; larger targets were slower), never more than a warp.
static int chebyLanes(int n)
{
    static const int forced = std::getenv("GF_CHEBY_T") ? std::atoi(std::getenv("GF_CHEBY_T")) : 0;
    if (forced > 0) return forced;
    int t = 1;
    static const long target = std::getenv("GF_CHEBY_TARGET") ? std::atol(std::getenv("GF_CHEBY_TARGET")) : 8192;
    while (t < 32 && long(n) * t < target) t <<= 1;
    return t;
}
static void chebyStep(const LduView& A, const double* invD, const double* bound, double weight, const double* xs, double* xd, const double* b)
{
    const int T = chebyLanes(A.n);
    if (T == 1) {
        if (A.loCoef) {   // cached lower faces (same operation order)
            forEach(A.n, [=] __device__(long c) {
                const double t = invD[c] * lduResidualRowCached(A, xs, b, int(c));
                xd[c] = xs[c] + (weight / bound[0]) * t;
            });
        } else {
            forEach(A.n, [=] __device__(long c) {
                const double t = invD[c] * lduResidualRow(A, xs, b, int(c));
                xd[c] = xs[c] + (weight / bound[0]) * t;
            });
        }
        return;
    }
    const long threads = long(A.n) * T;
    const unsigned blocks = unsigned((threads + TPB - 1) / TPB);
    switch (T) {
    case 2:  kChebyStepVec<2><<<blocks, TPB, 0, curStream()>>>(A, invD, bound, weight, xs, xd, b); break;
    case 4:  kChebyStepVec<4><<<blocks, TPB, 0, curStream()>>>(A, invD, bound, weight, xs, xd, b); break;
    case 8:  kChebyStepVec<8><<<blocks, TPB, 0, curStream()>>>(A, invD, bound, weight, xs, xd, b); break;
    case 16: kChebyStepVec<16><<<blocks, TPB, 0, curStream()>>>(A, invD, bound, weight, xs, xd, b); break;
    default: kChebyStepVec<32><<<blocks, TPB, 0, curStream()>>>(A, invD, bound, weight, xs, xd, b); break;
    }
    CK(cudaGetLastError());
}
// All Richardson steps of one smoothing call in one cooperative kernel: a grid-wide barrier separates the steps.
// T == 1: the scalar row formula with the lower-face cache; T > 1: the lane-split formula of kChebyStepVec (same
// arithmetic per row as the per-step kernels, so results are unchanged).
namespace cg = cooperative_groups;
template <int T>
__global__ void kChebyFused(LduView A, const double* invD, const double* bound, ChebyWeights W,
                            double* x, double* work, const double* b)
{
    cg::grid_group grid = cg::this_grid();
    const long gid = long(blockIdx.x) * blockDim.x + threadIdx.x;
    const long stride = long(gridDim.x) * blockDim.x;
    const long total = long(A.n) * T;
    for (int s = 0; s < W.n; ++s) {
        const double* src = (s & 1) ? work : x;
        double* dst = (s & 1) ? x : work;
        const double wgt = W.w[s] / bound[0];
        for (long base = 0; base < total; base += stride) {   // uniform trip count: every lane reaches the shuffles
            const long g = base + gid;
            const bool active = g < total;
            const long c = active ? g / T : 0;
            const int lane = int(g % T);
            if (T == 1) {
                if (active) { const double t = invD[c] * lduResidualRowCached(A, src, b, int(c)); dst[c] = src[c] + wgt * t; }
            } else {
                double sum = 0.0;
                if (active) {
                    for (int k = A.loStart[c] + lane; k < A.loStart[c + 1]; k += T) { const int f = A.loFace[k]; sum += A.lo[f] * src[A.l[f]]; }
                    for (int f = A.ownStart[c] + lane; f < A.ownStart[c + 1]; f += T) sum += A.up[f] * src[A.u[f]];
                }
#pragma unroll
                for (int o = T / 2; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o, T);
                if (active && lane == 0) {
                    const double t = invD[c] * ((b[c] - A.d[c] * src[c]) - sum);
                    dst[c] = src[c] + wgt * t;
                }
            }
        }
        grid.sync();
    }
}
template <int T>
static void launchChebyFused(const LduView& A, const double* invD, const double* bound, const ChebyWeights& W,
                             double* x, double* work, const double* b)
{
    static int maxBlocks = 0;   // co-resident blocks: occupancy x SM count (cooperative launch needs all resident)
    if (!maxBlocks) {
        int dev = 0, sms = 0, perSm = 0;
        CK(cudaGetDevice(&dev));
        CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, kChebyFused<T>, TPB, 0));
        maxBlocks = std::max(1, sms * perSm);
    }
    const long threads = long(A.n) * T;
    const int nb = int(std::min<long>(maxBlocks, (threads + TPB - 1) / TPB));
    LduView a = A; ChebyWeights w = W;
    void* args[] = {(void*)&a, (void*)&invD, (void*)&bound, (void*)&w, (void*)&x, (void*)&work, (void*)&b};
    CK(cudaLaunchCooperativeKernel((void*)kChebyFused<T>, dim3(nb), dim3(TPB), args, 0, curStream()));
}
static void chebyFusedSweeps(const LduView& A, const double* invD, const double* bound, const ChebyWeights& W,
                             double* x, double* work, const double* b)
{
    switch (chebyLanes(A.n)) {
    case 1:  launchChebyFused<1>(A, invD, bound, W, x, work, b); break;
    case 2:  launchChebyFused<2>(A, invD, bound, W, x, work, b); break;
    case 4:  launchChebyFused<4>(A, invD, bound, W, x, work, b); break;
    case 8:  launchChebyFused<8>(A, invD, bound, W, x, work, b); break;
    case 16: launchChebyFused<16>(A, invD, bound, W, x, work, b); break;
    default: launchChebyFused<32>(A, invD, bound, W, x, work, b); break;
    }
}

void chebyshevSmooth(const LduView& A, const double* invD, const double* bound,
                     double* x, const double* b, double* work, int degree, double ratio, int nSweeps)
{
    if (degree < 1 || degree > 16 || !std::isfinite(ratio) || ratio <= 1)
        throw std::runtime_error("invalid Chebyshev degree or spectral ratio");
    // Factored first-kind Chebyshev polynomial: Richardson steps at its roots.
    // Visit large roots first to limit intermediate growth for these low degrees.
    const double theta = 0.5 * (1 + 1 / ratio), delta = 0.5 * (1 - 1 / ratio);
    // Each Richardson step is one fused kernel (residual, Jacobi scaling and update) that reads the old iterate and
    // writes the new one, ping-ponging between x and work. Arithmetic order is unchanged, so results are bit-identical
    // to the former separate residual/update kernels.
    const int steps = nSweeps * degree;
    // weights are the same host values as before, in the same order
    // step s = sweep * degree + i visits root k = degree - 1 - i (large roots first)
    auto weightAt = [&](int s) { const int k = degree - 1 - s % degree; return 1.0 / (theta - delta * std::cos(3.14159265358979323846 * (k + 0.5) / degree)); };
    if ((A.loCoef || chebyLanes(A.n) > 1) && steps <= ChebyWeights::MAX && A.n > 0) {
        ChebyWeights W{}; W.n = steps;
        for (int s = 0; s < steps; ++s) W.w[s] = weightAt(s);
        chebyFusedSweeps(A, invD, bound, W, x, work, b);   // all steps in one cooperative kernel
    } else {
        const double* src = x; double* dst = work;
        for (int s = 0; s < steps; ++s) {
            chebyStep(A, invD, bound, weightAt(s), src, dst, b);
            if (src == x) { src = work; dst = x; } else { src = x; dst = work; }
        }
    }
    if (steps & 1) CK(cudaMemcpyAsync(x, work, size_t(A.n) * sizeof(double), cudaMemcpyDeviceToDevice, curStream()));
}

GamgHierarchy& OFSolvers::hierarchy(bool fwd, const SolverCtl& ctl)
{
    auto& h = H[fwd ? 1 : 0];
    if (!h) h = buildHierarchy(mesh, ctl, fwd);
    return *h;
}
void OFSolvers::skipGamgSolve(const SolverCtl& ctl)
{
    if (ctl.cacheAgglomeration) { if (!gamgCachedBuilt) { gamgCachedDir = gamgForward; gamgCachedBuilt = true; gamgForward ^= (hierarchy(gamgCachedDir, ctl).nCalls & 1); } }
    else { const bool d = gamgForward; gamgForward ^= (hierarchy(d, ctl).nCalls & 1); }
}

std::vector<int> OFSolvers::gamgLevelSizes(bool fwd)
{
    std::vector<int> s{mesh.nCells, a0.nFwdLevels, a0.nBwdLevels};
    if (auto& h = H[fwd ? 1 : 0]) for (size_t k = 1; k < h->L.size(); ++k) { s.push_back(h->L[k].addr.n); s.push_back(h->L[k].addr.nFwdLevels); s.push_back(h->L[k].addr.nBwdLevels); }
    return s;
}

// ===================================================================== device-side loop control
struct LoopCtl { double tol, relTol; int maxIter, minIter, inc; };
static LoopCtl loopCtl(const SolverCtl& c, int inc) { return LoopCtl{c.tol, c.relTol, c.maxIter, c.minIter, inc}; }
__device__ inline bool convergedD(double fin, double init, const LoopCtl& c)
{
    return fin < c.tol || (c.relTol > SMALL_ && fin < c.relTol * init);
}
// after normFactor (sc[1] = normFactor sum, sc[2] = sum|r|): if (minIter > 0 || !converged) enter the loop
__global__ void kLoopStart(const double* sc, SolveState* s, LoopCtl c, CondHandle h)
{
    s->nf = sc[1] + SMALL_; s->init = sc[2] / s->nf; s->fin = s->init;
    s->iters = 0; s->singular = 0; s->wArA = 1e20; s->wArAold = 0; s->alpha = 0;
    cudaGraphSetConditional(h, (c.minIter > 0 || !convergedD(s->fin, s->init, c)) ? 1u : 0u);
}
// end of an iteration (sc[0] = sum|r|): while ((iters += inc) < maxIter && !converged) || iters < minIter
__global__ void kLoopStep(const double* sc, SolveState* s, LoopCtl c, CondHandle h)
{
    if (s->singular) { cudaGraphSetConditional(h, 0u); return; }   // PCG checkSingularity: break
    s->fin = sc[0] / s->nf; s->iters += c.inc;
    cudaGraphSetConditional(h, ((s->iters < c.maxIter && !convergedD(s->fin, s->init, c)) || s->iters < c.minIter) ? 1u : 0u);
}

// lduMatrix::solver::normFactor with Apsi = A psi, r = b - Apsi -> sc[1] = sum(|Apsi - t| + |b - t|), sc[2] = sum|r|
// (OpenFOAM: t = sumA*gAverage(psi))
void OFSolvers::normFactor(const LduView& A, const double* b, const double* psi, double* Ap, double* res)
{
    const int n = A.n; double* sc = scal;
    lduAmul(A, psi, Ap);
    devSum<1>(n, [=] __device__(long i, double* a) { a[0] += psi[i]; }, sc);  // -> sc[0]
    devSum<2>(n, [=] __device__(long i, double* a) {
        const double xRef = sc[0] / n;
        const double t = lduSumARow(A, int(i)) * xRef;
        res[i] = b[i] - Ap[i];
        a[0] += fabs(Ap[i] - t) + fabs(b[i] - t);
        a[1] += fabs(res[i]);
    }, sc + 1);
}

void OFSolvers::solveAsync(const double* d, const double* up, const double* lo, const double* b, double* psi, const SolverCtl& ctl, SolveState* st, bool reuseMatrix)
{
    if (ctl.smoother == "Chebyshev" && (ctl.name != "GAMG" || ctl.chebyDegree < 1 || ctl.chebyDegree > 16 ||
        !std::isfinite(ctl.chebyRatio) || ctl.chebyRatio <= 1))
        throw std::runtime_error("Chebyshev requires symmetric GAMG, degree 1..16 and finite ratio > 1");
    const LduView A = view(a0, d, up, lo, coloured);
    bool dir = false;
    if (ctl.name == "GAMG") {
        if (lo) throw std::runtime_error("GAMG: asymmetric matrices not supported");
        if (ctl.nPreSweeps != 0 || ctl.interpolateCorrection || ctl.directSolveCoarsest || !ctl.scaleCorrection)
            throw std::runtime_error("GAMG: supported settings are nPreSweeps 0, interpolateCorrection no, scaleCorrection yes, directSolveCoarsest no");
        if (!capturing()) {   // host build + upload, never inside a capture
            hierarchy(true, ctl); hierarchy(false, ctl);
            if (ctl.smoother == "Chebyshev") { chebyFineNb.alloc(std::max<size_t>(a0.nF, 1)); chebyFineCoef.alloc(std::max<size_t>(a0.nF, 1)); }
        }
        // agglomeration (cacheAgglomeration no: rebuilt by every solver construction; forward_ carries over)
        if (ctl.cacheAgglomeration) { if (!gamgCachedBuilt) { gamgCachedDir = gamgForward; gamgCachedBuilt = true; gamgForward ^= (hierarchy(gamgCachedDir, ctl).nCalls & 1); } dir = gamgCachedDir; }
        else { dir = gamgForward; gamgForward ^= (hierarchy(dir, ctl).nCalls & 1); }
    } else if (ctl.name == "PCG") {
        if (lo) throw std::runtime_error("PCG needs a symmetric matrix");
        if (ctl.preconditioner != "DIC") throw std::runtime_error("PCG: only preconditioner DIC is supported");
    } else if (ctl.name == "smoothSolver") {
        if (ctl.nSweeps < 1) throw std::runtime_error("smoothSolver: nSweeps < 1 not supported");
        if ((ctl.smoother == "DIC" || ctl.smoother == "DICGaussSeidel") && lo) throw std::runtime_error("DIC smoothers need a symmetric matrix");
    } else throw std::runtime_error("OFSolvers: unsupported solver " + ctl.name);
    if (!reuseMatrix) preparedDirections = 0;
    const bool reuseCoarse = reuseMatrix && (preparedDirections & (1u << dir));
    if (ctl.name == "GAMG") preparedDirections |= 1u << dir;
    solveGraphs.run(SolveKey{&ctl, d, up, lo, b, psi, st, dir, coloured, reuseMatrix, reuseCoarse}, [&] {
        if (ctl.name == "smoothSolver") smoothSolver(A, b, psi, ctl, st);
        else if (ctl.name == "PCG") pcg(A, b, psi, ctl, st);
        else gamg(A, b, psi, ctl, st, dir, reuseMatrix, reuseCoarse);
    });
}

Perf OFSolvers::solve(const double* d, const double* up, const double* lo, const double* b, double* psi, const SolverCtl& ctl)
{
    if (state.n == 0) state.alloc(1);
    solveAsync(d, up, lo, b, psi, ctl, state.p);
    const SolveState s = state.download()[0];
    return Perf{s.init, s.fin, s.iters};
}

// lduMatrix::smoother::New(...)->smooth(psi, source, cmpt, nSweeps)
void OFSolvers::smooth(const LduAddr& a, const LduView& A, const std::string& sm, double* rDp, double* psi, const double* b,
                       double* bP, double* rAp, int nSweeps, bool rDready,
                       const double* bound, int degree, double ratio)
{
    if (sm == "Chebyshev") {
        if (!bound) throw std::runtime_error("Chebyshev spectral bound not prepared");
        chebyshevSmooth(A, rDp, bound, psi, b, rAp, degree, ratio, nSweeps);
    }
    else if (sm == "symGaussSeidel") symGaussSeidel(a, A, psi, b, bP, nSweeps);
    else if (sm == "GaussSeidel") gaussSeidel(a, A, psi, b, bP, nSweeps);
    else if (sm == "DIC" || sm == "DICGaussSeidel") {
        if (!rDready) dicReciprocalD(a, A, rDp);
        dicSmooth(a, A, rDp, psi, b, rAp, nSweeps);
        if (sm == "DICGaussSeidel") gaussSeidel(a, A, psi, b, bP, nSweeps);
    } else throw std::runtime_error("unsupported smoother " + sm);
}

// smoothSolver::solve
void OFSolvers::smoothSolver(const LduView& A, const double* b, double* psi, const SolverCtl& ctl, SolveState* st)
{
    const bool dic = ctl.smoother == "DIC" || ctl.smoother == "DICGaussSeidel";
    const LoopCtl lc = loopCtl(ctl, ctl.nSweeps);
    double* res = r; double* sc = scal;
    deviceWhile([&](CondHandle h) {
        normFactor(A, b, psi, Apsi, r);
        if (dic) dicReciprocalD(a0, A, rD);
        kLoopStart<<<1, 1, 0, curStream()>>>(sc, st, lc, h);
    }, [&](CondHandle h) {
        smooth(a0, A, ctl.smoother, rD, psi, b, bPrime, rA, ctl.nSweeps, true);
        devSum<1>(A.n, [=] __device__(long i, double* a) { const double ri = lduResidualRow(A, psi, b, int(i)); res[i] = ri; a[0] += fabs(ri); }, sc);
        kLoopStep<<<1, 1, 0, curStream()>>>(sc, st, lc, h);
    });
}

// PCG::scalarSolve with DICPreconditioner
__global__ void kPcgBeta(const double* sc, SolveState* s) { s->wArAold = s->wArA; s->wArA = sc[0]; }
__global__ void kPcgAlpha(const double* sc, SolveState* s, double vsmall)
{
    const double wApA = sc[0];
    s->singular = fabs(wApA) / s->nf < vsmall;   // checkSingularity
    s->alpha = s->wArA / wApA;
}
void OFSolvers::pcg(const LduView& A, const double* b, double* psi, const SolverCtl& ctl, SolveState* st)
{
    double* rr = r; double* w = wA; double* p = pA; double* sc = scal;
    const LoopCtl lc = loopCtl(ctl, 1);
    deviceWhile([&](CondHandle h) {
        normFactor(A, b, psi, w, rr);   // wA = A psi, rA = source - wA
        dicReciprocalD(a0, A, rD);
        kLoopStart<<<1, 1, 0, curStream()>>>(sc, st, lc, h);
    }, [&](CondHandle h) {
        dicPrecondition(a0, A, rD, rr, w);
        devSum<1>(A.n, [=] __device__(long i, double* a) { a[0] += w[i] * rr[i]; }, sc);
        kPcgBeta<<<1, 1, 0, curStream()>>>(sc, st);
        forEach(A.n, [=] __device__(long i) { p[i] = st->iters == 0 ? w[i] : w[i] + (st->wArA / st->wArAold) * p[i]; });
        lduAmul(A, p, w);
        devSum<1>(A.n, [=] __device__(long i, double* a) { a[0] += w[i] * p[i]; }, sc);
        kPcgAlpha<<<1, 1, 0, curStream()>>>(sc, st, VSMALL_);
        devSum<1>(A.n, [=] __device__(long i, double* a) {
            if (st->singular) return;
            const double alpha = st->alpha;
            psi[i] += alpha * p[i]; rr[i] -= alpha * w[i]; a[0] += fabs(rr[i]);
        }, sc);
        kLoopStep<<<1, 1, 0, curStream()>>>(sc, st, lc, h);
    });
}

// ===================================================================== GAMG
// coarsest level: PCG + DIC, executed sequentially by one thread (exact OpenFOAM loops, incl. sums)
struct CoarsestArgs {
    int n, nF; const int *l, *u; const double *d, *up, *b; double* x; double* work; double tol, relTol; int maxIter;
};
__global__ void kCoarsestPCG(CoarsestArgs c)
{
    if (threadIdx.x || blockIdx.x) return;
    const int n = c.n, nF = c.nF;
    double *rD = c.work, *rA = rD + n, *wA = rA + n, *pA = wA + n, *tmp = pA + n;
    auto amul = [&](const double* x, double* y) {
        for (int i = 0; i < n; ++i) y[i] = c.d[i] * x[i];
        for (int f = 0; f < nF; ++f) { y[c.u[f]] += c.up[f] * x[c.l[f]]; y[c.l[f]] += c.up[f] * x[c.u[f]]; }
    };
    for (int i = 0; i < n; ++i) c.x[i] = 0.0;
    amul(c.x, wA);
    for (int i = 0; i < n; ++i) rA[i] = c.b[i] - wA[i];
    // normFactor
    double xs = 0; for (int i = 0; i < n; ++i) xs += c.x[i];
    const double xRef = xs / n;
    for (int i = 0; i < n; ++i) tmp[i] = c.d[i];
    for (int f = 0; f < nF; ++f) { tmp[c.u[f]] += c.up[f]; tmp[c.l[f]] += c.up[f]; }
    for (int i = 0; i < n; ++i) tmp[i] *= xRef;
    double nf = 0; for (int i = 0; i < n; ++i) nf += fabs(wA[i] - tmp[i]) + fabs(c.b[i] - tmp[i]);
    nf += SMALL_;
    double s = 0; for (int i = 0; i < n; ++i) s += fabs(rA[i]);
    const double init = s / nf; double fin = init;
    auto conv = [&](double fr) { return fr < c.tol || (c.relTol > SMALL_ && fr < c.relTol * init); };
    if (conv(fin)) return;
    for (int i = 0; i < n; ++i) rD[i] = c.d[i];
    for (int f = 0; f < nF; ++f) rD[c.u[f]] -= c.up[f] * c.up[f] / rD[c.l[f]];
    for (int i = 0; i < n; ++i) rD[i] = 1.0 / rD[i];
    double wArA = 1e20, wArAold; int it = 0;
    do {
        wArAold = wArA;
        for (int i = 0; i < n; ++i) wA[i] = rD[i] * rA[i];
        for (int f = 0; f < nF; ++f) wA[c.u[f]] -= rD[c.u[f]] * c.up[f] * wA[c.l[f]];
        for (int f = nF - 1; f >= 0; --f) wA[c.l[f]] -= rD[c.l[f]] * c.up[f] * wA[c.u[f]];
        wArA = 0; for (int i = 0; i < n; ++i) wArA += wA[i] * rA[i];
        if (it == 0) for (int i = 0; i < n; ++i) pA[i] = wA[i];
        else { const double beta = wArA / wArAold; for (int i = 0; i < n; ++i) pA[i] = wA[i] + beta * pA[i]; }
        amul(pA, wA);
        double wApA = 0; for (int i = 0; i < n; ++i) wApA += wA[i] * pA[i];
        if (fabs(wApA) / nf < VSMALL_) break;
        const double alpha = wArA / wApA;
        for (int i = 0; i < n; ++i) { c.x[i] += alpha * pA[i]; rA[i] -= alpha * wA[i]; }
        s = 0; for (int i = 0; i < n; ++i) s += fabs(rA[i]);
        fin = s / nf;
    } while (++it < c.maxIter && !conv(fin));
}

// GAMGSolver::scale: field = sf*field + (source - sf*A field)/D, sf = (field.source)/stabilise(field.A field)
static void gamgScale(const LduView& A, double* field, double* Acf, const double* source, double* sc)
{
    lduAmul(A, field, Acf);
    devSum<2>(A.n, [=] __device__(long i, double* a) { a[0] += field[i] * source[i]; a[1] += field[i] * Acf[i]; }, sc);
    forEach(A.n, [=] __device__(long i) {
        const double s1 = sc[1];
        const double sf = sc[0] / (s1 >= 0 ? s1 + VSMALL_ : s1 - VSMALL_);
        field[i] = sf * field[i] + (source[i] - sf * Acf[i]) / A.d[i];
    });
}

void OFSolvers::gamg(const LduView& A, const double* b, double* psi, const SolverCtl& ctl, SolveState* st, bool dir, bool reuseMatrix, bool reuseCoarse)
{
    GamgHierarchy& H_ = hierarchy(dir, ctl);
    auto& L = H_.L;
    const int K = int(L.size()) - 1;                  // number of coarse levels; coarsest = K
    double *Ap = Apsi, *res = r, *corr0 = rA, *sc = scal;
    const LoopCtl lc = loopCtl(ctl, 1);
    auto lv = [&](int k) { return view(L[k].addr, L[k].d, L[k].up, nullptr, coloured); };
    const bool cheby = ctl.smoother == "Chebyshev";
    // the lower-face cache is valid for the matrix prepared with the Chebyshev bounds (same lifetime)
    auto withCache = [&](LduView V, const int* nb, const double* coef) { if (cheby) { V.loNb = nb; V.loCoef = coef; } return V; };
    auto restrictTo = [&](int k, const double* fine) {   // restrictField: cf = 0; cf[map[i]] += ff[i] (i ascending)
        const int *gcS = L[k].gcS, *gc = L[k].gc; double* cs = L[k].src;
        forEach(L[k].addr.n, [=] __device__(long c) { double s = 0.0; for (int q = gcS[c]; q < gcS[c + 1]; ++q) s += fine[gc[q]]; cs[c] = s; });
    };
    auto prolongTo = [&](int k, double* fine, long nFine) {  // prolongField: ff[i] = cf[map[i]]
        const int* mp = L[k].map; const double* cc = L[k].corr;
        forEach(nFine, [=] __device__(long i) { fine[i] = cc[mp[i]]; });
    };
    deviceWhile([&](CondHandle h) {
    normFactor(A, b, psi, Ap, res);   // finestResidual = source - Apsi
    // coarse matrices (agglomerateMatrix, symmetric): diag = sum fine diag (cells ascending) + 2*upper (internal faces ascending)
    if (!reuseCoarse) for (int k = 1; k <= K; ++k) {
        const double* fd = k == 1 ? A.d : L[k - 1].d.p;
        const double* fu = k == 1 ? A.up : L[k - 1].up.p;
        GLevel& g = L[k];
        const int *gcS = g.gcS, *gc = g.gc, *giS = g.giS, *gi = g.gi, *gfS = g.gfS, *gf = g.gf;
        double *cd = g.d, *cu = g.up;
        forEach(g.addr.n, [=] __device__(long c) {
            double s = 0.0;
            for (int q = gcS[c]; q < gcS[c + 1]; ++q) s += fd[gc[q]];
            for (int q = giS[c]; q < giS[c + 1]; ++q) s += 2 * fu[gi[q]];
            cd[c] = s;
        });
        forEach(g.addr.nF, [=] __device__(long f) { double s = 0.0; for (int q = gfS[f]; q < gfS[f + 1]; ++q) s += fu[gf[q]]; cu[f] = s; });
    }
    // smoothers: DIC reciprocal diagonals (DIC / DICGaussSeidel)
    const bool dic = ctl.smoother == "DIC" || ctl.smoother == "DICGaussSeidel";
    if (dic) {
        if (!reuseMatrix) dicReciprocalD(a0, A, rD);
        if (!reuseCoarse) for (int k = 1; k <= K; ++k) dicReciprocalD(L[k].addr, view(L[k].addr, L[k].d, L[k].up, nullptr, coloured), L[k].rD);
    }
    if (cheby) {
        if (!reuseMatrix) prepareChebyshev(A, rD, chebyBound, chebyFineNb.p, chebyFineCoef.p);
        if (!reuseCoarse) for (int k = 1; k <= K; ++k)
            prepareChebyshev(lv(k), L[k].rD, L[k].chebyBound, L[k].chebyNb.p, L[k].chebyCoef.p);
    }
    kLoopStart<<<1, 1, 0, curStream()>>>(sc, st, lc, h);
    }, [&](CondHandle h) {
        // ---- V-cycle (nPreSweeps 0)
        restrictTo(1, res);
        for (int k = 1; k < K; ++k) restrictTo(k + 1, L[k].src);
        {
            GLevel& g = L[K];
            CoarsestArgs ca{g.addr.n, g.addr.nF, g.addr.l, g.addr.u, g.d, g.up, g.src, g.corr, H_.coarsestWork, ctl.tol, ctl.relTol, 1000};
            kCoarsestPCG<<<1, 1, 0, curStream()>>>(ca); CK(cudaGetLastError());
        }
        for (int k = K - 1; k >= 1; --k) {               // OpenFOAM leveli = k - 1
            const int leveli = k - 1;
            prolongTo(k + 1, L[k].corr, L[k].addr.n);
            if (leveli < (K - 1) - 1) gamgScale(lv(k), L[k].corr, L[k].Acf, L[k].src, sc);
            const int nPost = std::min(ctl.nPostSweeps + ctl.postSweepsLevelMultiplier * leveli, ctl.maxPostSweeps);
            smooth(L[k].addr, withCache(lv(k), L[k].chebyNb.p, L[k].chebyCoef.p), ctl.smoother, L[k].rD, L[k].corr, L[k].src, L[k].bPrime, L[k].rA, nPost, true,
                   L[k].chebyBound, ctl.chebyDegree, ctl.chebyRatio);
        }
        prolongTo(1, corr0, A.n);
        gamgScale(A, corr0, Ap, res, sc);
        forEach(A.n, [=] __device__(long i) { psi[i] += corr0[i]; });
        smooth(a0, withCache(A, chebyFineNb.p, chebyFineCoef.p), ctl.smoother, rD, psi, b, bPrime, wA, ctl.nFinestSweeps, true,
               chebyBound, ctl.chebyDegree, ctl.chebyRatio);
        // ---- residual
        lduAmul(A, psi, Ap);
        devSum<1>(A.n, [=] __device__(long i, double* a) { const double ri = b[i] - Ap[i]; res[i] = ri; a[0] += fabs(ri); }, sc);
        kLoopStep<<<1, 1, 0, curStream()>>>(sc, st, lc, h);
    });
}

} // namespace gf
