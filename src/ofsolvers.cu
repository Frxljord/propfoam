// ofsolvers.cu: see ofsolvers.cuh
#include "ofsolvers.cuh"

#include <thrust/binary_search.h>
#include <thrust/execution_policy.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include "mesh.hpp"
#include "vec.hpp"
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cooperative_groups.h>
#include <cmath>
#include <stdexcept>

namespace gf {

// Richardson weights of one smoothing call (kernel parameter, so no device memory and no host copy in graphs)
struct ChebyWeights { static constexpr int MAX = 32; double w[MAX]; int n; };

static constexpr double GREAT_ = 1e15;     // GREAT

// ===================================================================== GAMG hierarchy (host build)
struct GLevel {                       // coarse level k >= 1 (OpenFOAM matrixLevels_[k-1])
    LduAddr addr;
    DArray<int> map;                  // restrictAddressing of the finer level (finer cell -> cell here)
    DArray<int> gcS, gc, giS, gi, gfS, gf;  // gathers from the finer level: cells, internal faces, faces
    DArray<double> d, up, rD, corr, src, bPrime, rA, Acf, chebyBound;
    DArray<int> chebyNb; DArray<double> chebyCoef;   // lower-face cache for the Chebyshev smoother (see LduView)
};
struct InterfaceLevel {
    int n = 0;                        // entries (cell, other), sorted; each sums the entries g[gS[e]..] of the finer level (level 0: faces)
    DArray<int> cell, other, gS, g; DArray<double> up;
    // rows with room for them; kept while they fit
    int nRow = 0, nPads = 0; DArray<int> row, rowId, cap, pads, run;
};
struct Coef8; template<class C> struct MHier;   // mixedmg.cuh
struct GamgHierarchy {
    int nCalls = 0;                   // pairGAMGAgglomeration::agglomerate calls (each toggles forward_)
    std::vector<GLevel> L;            // L[0] unused (finest = mesh)
    DArray<double> coarsestWork;
    std::vector<InterfaceLevel> I; bool moved = false;   // sliding mesh: couplings per level; moved: not yet in the low-precision levels
    std::shared_ptr<MHier<float>> m32; std::shared_ptr<MHier<__half>> m16; std::shared_ptr<MHier<Coef8>> m8;   // low-precision V-cycle levels, built on first use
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

// faces: use only these internal faces of m
static std::unique_ptr<GamgHierarchy> buildHierarchy(const Mesh& m, const SolverCtl& ctl, bool forward, const std::vector<int>* faces = nullptr)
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
    if (faces) {
        HostAddr a; a.n = fine.n; std::vector<double> x;
        for (int f : *faces) { a.l.push_back(fine.l[f]); a.u.push_back(fine.u[f]); x.push_back(w[f]); }
        fine = std::move(a); w = std::move(x);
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
    allocateWork();
}
OFSolvers::OFSolvers(const Mesh& m, LduAddr&& addressing) : mesh(m), a0(std::move(addressing)) { allocateWork(); }
void OFSolvers::allocateWork()
{
    for (auto* a : {&Apsi, &r, &bPrime, &rA, &rD, &wA, &pA}) a->alloc(mesh.nCells);
    scal.alloc(8);
    chebyBound.alloc(1);
}
OFSolvers::~OFSolvers() = default;
void OFSolvers::rebind(LduAddr& addressing)
{
    solveGraphs.clear();
    std::swap(a0, addressing);
    if (!sliding) { H[0].reset(); H[1].reset(); }
    preparedDirections = 0; gamgCachedBuilt = false;
}

// block-wide maximum of one value per thread, valid in thread 0
__device__ inline double blockMax(double mx)
{
    __shared__ double sh[TPB];
    sh[threadIdx.x] = mx;
    __syncthreads();
    for (int s = TPB / 2; s; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] = fmax(sh[threadIdx.x], sh[threadIdx.x + s]);
        __syncthreads();
    }
    return sh[0];
}
// Gershgorin bound for the Jacobi-preconditioned operator. The absolute
// diagonal handles both positive and negative definite Laplacian conventions.
__global__ void kChebyBounds(LduView A, double* invD, double* partial)
{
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
    const double m = blockMax(mx);
    if (!threadIdx.x) partial[blockIdx.x] = m;
}
__global__ void kChebyBoundMax(int n, const double* partial, double* bound)
{
    double mx = 1.0;
    for (int i = threadIdx.x; i < n; i += TPB) mx = fmax(mx, partial[i]);
    const double m = blockMax(mx);
    if (!threadIdx.x) bound[0] = 1.05 * m;
}
void prepareChebyshev(const LduView& A, double* invD, double* bound, int* loNb, double* loCoef)
{
    const int nb = std::min(RED_BLOCKS, std::max(1, nblk(A.n)));
    double* partial = SB().part;
    kChebyBounds<<<nb, TPB, 0, curStream()>>>(A, invD, partial);
    kChebyBoundMax<<<1, TPB, 0, curStream()>>>(nb, partial, bound);
    CK(cudaGetLastError());
    // lower-face cache of the current coefficients (rebuilt whenever the matrix changes, like invD / bound)
    if (loNb) forEach(A.nF, [=] __device__(long k) { const int f = A.loFace[k]; loNb[k] = A.l[f]; loCoef[k] = A.lo[f]; });
}
// Coarse GAMG levels have few rows with many faces each: one thread per row leaves the GPU latency bound. Use T
// lanes per row (T | 32) with a shuffle reduction. T == 1 keeps the exact serial row order.
// Off-diagonal row sum of cell c; every lane of the warp must call it (inactive rows included).
template <int T>
__device__ inline double laneOffDiagSum(const LduView& A, const double* xs, long c, int lane, bool active)
{
    double s = 0.0;
    if (active) {
        for (int k = A.loStart[c] + lane; k < A.loStart[c + 1]; k += T) { const int f = A.loFace[k]; s += A.lo[f] * xs[A.l[f]]; }
        for (int f = A.ownStart[c] + lane; f < A.ownStart[c + 1]; f += T) s += A.up[f] * xs[A.u[f]];
    }
#pragma unroll
    for (int o = T / 2; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o, T);
    return s;
}
template <int T>
__global__ void kChebyStepVec(LduView A, const double* invD, const double* bound, double weight,
                              const double* xs, double* xd, const double* b)
{
    const long gid = long(blockIdx.x) * blockDim.x + threadIdx.x;
    const long c = gid / T;
    const int lane = int(gid % T);
    const bool active = c < A.n;
    const double s = laneOffDiagSum<T>(A, xs, c, lane, active);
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
// f(std::integral_constant<int, T>) for the lane count T of a level of n rows
template <class F>
static void withChebyLanes(int n, F f)
{
    switch (chebyLanes(n)) {
    case 1:  f(std::integral_constant<int, 1>{}); break;
    case 2:  f(std::integral_constant<int, 2>{}); break;
    case 4:  f(std::integral_constant<int, 4>{}); break;
    case 8:  f(std::integral_constant<int, 8>{}); break;
    case 16: f(std::integral_constant<int, 16>{}); break;
    default: f(std::integral_constant<int, 32>{}); break;
    }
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
    withChebyLanes(A.n, [&](auto lanes) {
        constexpr int L = decltype(lanes)::value;
        if constexpr (L > 1) {
            const unsigned blocks = unsigned((long(A.n) * L + TPB - 1) / TPB);
            kChebyStepVec<L><<<blocks, TPB, 0, curStream()>>>(A, invD, bound, weight, xs, xd, b);
        }
    });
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
                const double sum = laneOffDiagSum<T>(A, src, c, lane, active);
                if (active && lane == 0) {
                    const double t = invD[c] * ((b[c] - A.d[c] * src[c]) - sum);
                    dst[c] = src[c] + wgt * t;
                }
            }
        }
        grid.sync();
    }
}
// co-resident blocks: occupancy x SM count (a cooperative launch needs all of them resident)
template <class K>
static int cooperativeBlocks(K kernel)
{
    int dev = 0, sms = 0, perSm = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, kernel, TPB, 0));
    return std::max(1, sms * perSm);
}
template <int T>
static void launchChebyFused(const LduView& A, const double* invD, const double* bound, const ChebyWeights& W,
                             double* x, double* work, const double* b)
{
    static const int maxBlocks = cooperativeBlocks(kChebyFused<T>);
    const long threads = long(A.n) * T;
    const int nb = int(std::min<long>(maxBlocks, (threads + TPB - 1) / TPB));
    LduView a = A; ChebyWeights w = W;
    void* args[] = {(void*)&a, (void*)&invD, (void*)&bound, (void*)&w, (void*)&x, (void*)&work, (void*)&b};
    CK(cudaLaunchCooperativeKernel((void*)kChebyFused<T>, dim3(nb), dim3(TPB), args, 0, curStream()));
}
static void chebyFusedSweeps(const LduView& A, const double* invD, const double* bound, const ChebyWeights& W,
                             double* x, double* work, const double* b)
{
    withChebyLanes(A.n, [&](auto lanes) { launchChebyFused<decltype(lanes)::value>(A, invD, bound, W, x, work, b); });
}

// Richardson weight (times the spectral bound) of step s = sweep * degree + i: root k = degree - 1 - i, large roots first
static double chebyWeight(int s, int degree, double ratio)
{
    const double theta = 0.5 * (1 + 1 / ratio), delta = 0.5 * (1 - 1 / ratio);
    const int k = degree - 1 - s % degree;
    return 1.0 / (theta - delta * std::cos(PI * (k + 0.5) / degree));
}
void chebyshevSmooth(const LduView& A, const double* invD, const double* bound,
                     double* x, const double* b, double* work, int degree, double ratio, int nSweeps)
{
    if (degree < 1 || degree > 16 || !std::isfinite(ratio) || ratio <= 1)
        throw std::runtime_error("invalid Chebyshev degree or spectral ratio");
    // Factored first-kind Chebyshev polynomial: Richardson steps at its roots.
    // Visit large roots first to limit intermediate growth for these low degrees.
    // Each Richardson step is one fused kernel (residual, Jacobi scaling and update) that reads the old iterate and
    // writes the new one, ping-ponging between x and work. Arithmetic order is unchanged, so results are bit-identical
    // to the former separate residual/update kernels.
    const int steps = nSweeps * degree;
    auto weightAt = [&](int s) { return chebyWeight(s, degree, ratio); };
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

static bool usesMixedCycle(const SolverCtl& ctl) { return ctl.smoother == "Chebyshev" && ctl.cyclePrecision != 64; }
static void prepareMixedLevels(GamgHierarchy& H, const SolverCtl& ctl, const LduAddr& a0);   // after mixedmg.cuh below
static void prepareFloatRows(GamgHierarchy& H, const SolverCtl& ctl);

GamgHierarchy& OFSolvers::hierarchy(bool fwd, const SolverCtl& ctl)
{
    auto& h = H[fwd ? 1 : 0];
    if (!h) h = buildHierarchy(mesh, ctl, fwd);
    return *h;
}
// agglomeration (cacheAgglomeration no: rebuilt by every solver construction; forward_ carries over)
void OFSolvers::prepareCG(const SolverCtl& ctl)
{
    if (!ctl.cycleCG) return;
    cgP.alloc(a0.n); cgS.alloc(4); if (ctl.cgPrecision == 32) { cgE.alloc(a0.n); cgR.alloc(a0.n); cgQ32.alloc(a0.n); } if (ctl.cgPrecision != 32 || !coefsFitFloat || ctl.relTol < 1e-3) cgQ.alloc(a0.n);
}
bool OFSolvers::agglomerate(const SolverCtl& ctl)
{
    if (ctl.cacheAgglomeration && gamgCachedBuilt) return gamgCachedDir;
    const bool dir = gamgForward;
    gamgForward ^= (hierarchy(dir, ctl).nCalls & 1);
    if (ctl.cacheAgglomeration) { gamgCachedDir = dir; gamgCachedBuilt = true; }
    return dir;
}
void OFSolvers::skipGamgSolve(const SolverCtl& ctl) { agglomerate(ctl); }

std::vector<int> OFSolvers::gamgLevelSizes(bool fwd)
{
    std::vector<int> s{mesh.nCells, a0.nFwdLevels, a0.nBwdLevels};
    if (auto& h = H[fwd ? 1 : 0]) for (size_t k = 1; k < h->L.size(); ++k) { s.push_back(h->L[k].addr.n); s.push_back(h->L[k].addr.nFwdLevels); s.push_back(h->L[k].addr.nBwdLevels); }
    return s;
}

// ===================================================================== device-side loop control
struct LoopCtl { double tol, relTol; int maxIter, minIter, inc; };
static LoopCtl loopCtl(const SolverCtl& c, int inc) { return LoopCtl{c.tol, c.relTol, c.maxIter, c.minIter, inc}; }
// after normFactor (sc[1] = normFactor sum, sc[2] = sum|r|): if (minIter > 0 || !converged) enter the loop
__global__ void kLoopStart(const double* sc, SolveState* s, LoopCtl c, CondHandle h)
{
    s->nf = sc[1] + SOLVER_SMALL; s->init = sc[2] / s->nf; s->fin = s->init;
    s->iters = 0; s->singular = 0; s->wArA = 1e20; s->wArAold = 0; s->alpha = 0;
    h.set((c.minIter > 0 || !converged(s->fin, s->init, c.tol, c.relTol)) ? 1u : 0u);
}
// end of an iteration (sc[0] = sum|r|): while ((iters += inc) < maxIter && !converged) || iters < minIter
// after kLoopStart and a correction of the initial guess: its residual. The tolerances stay relative to the residual kLoopStart saw.
__global__ void kLoopGuess(const double* sc, SolveState* s, LoopCtl c, CondHandle h)
{
    s->fin = sc[0] / s->nf;
    h.set((!converged(s->fin, s->init, c.tol, c.relTol) || c.minIter > 0) ? 1u : 0u);
}
__global__ void kLoopStep(const double* sc, SolveState* s, LoopCtl c, CondHandle h)
{
    if (s->singular) { h.set(0u); return; }   // PCG checkSingularity: break
    s->fin = sc[0] / s->nf; s->iters += c.inc;
    h.set(((s->iters < c.maxIter && !converged(s->fin, s->init, c.tol, c.relTol)) || s->iters < c.minIter) ? 1u : 0u);
}

// lduMatrix::solver::normFactor with Apsi = A psi, r = b - Apsi -> sc[1] = sum(|Apsi - t| + |b - t|), sc[2] = sum|r|
// (OpenFOAM: t = sumA*gAverage(psi))
void OFSolvers::normFactor(const LduView& A, const double* b, const double* psi, double* Ap, double* res)
{
    const int n = A.n; double* sc = scal;
    devSum<1>(n, [=] __device__(long i, double* a) { a[0] += psi[i]; }, sc);  // -> sc[0]
    devSum<2>(n, [=] __device__(long i, double* a) {
        const double xRef = sc[0] / n;
        double ax, sum; lduAmulSumRow(A, psi, int(i), ax, sum);
        const double t = sum * xRef;
        Ap[i] = ax; res[i] = b[i] - ax;
        a[0] += fabs(ax - t) + fabs(b[i] - t);
        a[1] += fabs(res[i]);
    }, sc + 1);
}

static bool usesDic(const std::string& smoother) { return smoother == "DIC" || smoother == "DICGaussSeidel"; }

void OFSolvers::solveAsync(const double* d, const double* up, const double* lo, const double* b, double* psi, const SolverCtl& ctl, SolveState* st, bool reuseMatrix)
{
    if (ctl.smoother == "Chebyshev" && (ctl.name != "GAMG" || ctl.chebyDegree < 1 || ctl.chebyDegree > 16 ||
        !std::isfinite(ctl.chebyRatio) || ctl.chebyRatio <= 1))
        throw std::runtime_error("Chebyshev requires symmetric GAMG, degree 1..16 and finite ratio > 1");
    if (ctl.cyclePrecision != 64 && (ctl.smoother != "Chebyshev" || (ctl.cyclePrecision != 32 && ctl.cyclePrecision != 16 && ctl.cyclePrecision != 8)))
        throw std::runtime_error("the V-cycle precision is 64, 32, 16 or 8 bits, the last three with the Chebyshev smoother");
    const LduView A = view(a0, d, up, lo, coloured);
    bool dir = false;
    if (ctl.name == "GAMG") {
        if (lo) throw std::runtime_error("GAMG: asymmetric matrices not supported");
        if (ctl.nPreSweeps != 0 || ctl.interpolateCorrection || ctl.directSolveCoarsest || !ctl.scaleCorrection)
            throw std::runtime_error("GAMG: supported settings are nPreSweeps 0, interpolateCorrection no, scaleCorrection yes, directSolveCoarsest no");
        if (sliding) { if (!usesMixedCycle(ctl) || !coloured) throw std::runtime_error("GAMG on a sliding mesh needs the low-precision V-cycle and coloured sweeps"); prepareSlidingLevels(ctl); }
        else if (!capturing()) {   // host build + upload, never inside a capture
            hierarchy(true, ctl); hierarchy(false, ctl);
            if (usesMixedCycle(ctl)) { prepareMixedLevels(hierarchy(true, ctl), ctl, a0); prepareMixedLevels(hierarchy(false, ctl), ctl, a0);
                if (ctl.cycleCG) { prepareCG(ctl); }
                if (coefsFitFloat) { prepareFloatRows(hierarchy(true, ctl), ctl); prepareFloatRows(hierarchy(false, ctl), ctl); } }
            else if (ctl.smoother == "Chebyshev") { chebyFineNb.alloc(std::max<size_t>(a0.nF, 1)); chebyFineCoef.alloc(std::max<size_t>(a0.nF, 1)); }
        }
        dir = sliding || agglomerate(ctl);
    } else if (ctl.name == "PCG") {
        if (lo) throw std::runtime_error("PCG needs a symmetric matrix");
        if (ctl.preconditioner != "DIC") throw std::runtime_error("PCG: only preconditioner DIC is supported");
    } else if (ctl.name == "smoothSolver") {
        if (ctl.nSweeps < 1) throw std::runtime_error("smoothSolver: nSweeps < 1 not supported");
        if (usesDic(ctl.smoother) && lo) throw std::runtime_error("DIC smoothers need a symmetric matrix");
    } else throw std::runtime_error("OFSolvers: unsupported solver " + ctl.name);
    if (!reuseMatrix) preparedDirections = 0;
    const bool reuseCoarse = reuseMatrix && (preparedDirections & (1u << dir));
    if (ctl.name == "GAMG") preparedDirections |= 1u << dir;
    const bool warm = psiKept && reuseMatrix && ctl.name == "GAMG" && usesMixedCycle(ctl);
    solveGraphs.run(SolveKey{&ctl, d, up, lo, b, psi, st, dir, coloured, reuseMatrix, reuseCoarse, warm, coefsFitFloat, ctl.cycleCG && ctl.cycleGuess ? guess : nullptr}, [&] {
        if (ctl.name == "smoothSolver") smoothSolver(A, b, psi, ctl, st);
        else if (ctl.name == "PCG") pcg(A, b, psi, ctl, st);
        else gamg(A, b, psi, ctl, st, dir, reuseMatrix, reuseCoarse, warm);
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
    else if (usesDic(sm)) {
        if (!rDready) dicReciprocalD(a, A, rDp);
        dicSmooth(a, A, rDp, psi, b, rAp, nSweeps);
        if (sm == "DICGaussSeidel") gaussSeidel(a, A, psi, b, bP, nSweeps);
    } else throw std::runtime_error("unsupported smoother " + sm);
}

// res = b - A psi, sc[0] = sum|res|
static void residualSum(const LduView& A, const double* psi, const double* b, double* res, double* sc)
{
    devSum<1>(A.n, [=] __device__(long i, double* a) { const double ri = lduResidualRow(A, psi, b, int(i)); res[i] = ri; a[0] += fabs(ri); }, sc);
}

// smoothSolver::solve
void OFSolvers::smoothSolver(const LduView& A, const double* b, double* psi, const SolverCtl& ctl, SolveState* st)
{
    const bool dic = usesDic(ctl.smoother);
    const LoopCtl lc = loopCtl(ctl, ctl.nSweeps);
    double* res = r; double* sc = scal;
    deviceWhile([&](CondHandle h) {
        normFactor(A, b, psi, Apsi, r);
        if (dic) dicReciprocalD(a0, A, rD);
        kLoopStart<<<1, 1, 0, curStream()>>>(sc, st, lc, h);
    }, [&](CondHandle h) {
        smooth(a0, A, ctl.smoother, rD, psi, b, bPrime, rA, ctl.nSweeps, true);
        residualSum(A, psi, b, res, sc);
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
        kPcgAlpha<<<1, 1, 0, curStream()>>>(sc, st, VSMALL);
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
    nf += SOLVER_SMALL;
    double s = 0; for (int i = 0; i < n; ++i) s += fabs(rA[i]);
    const double init = s / nf; double fin = init;
    auto conv = [&](double fr) { return converged(fr, init, c.tol, c.relTol); };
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
        if (fabs(wApA) / nf < VSMALL) break;
        const double alpha = wArA / wApA;
        for (int i = 0; i < n; ++i) { c.x[i] += alpha * pA[i]; rA[i] -= alpha * wA[i]; }
        s = 0; for (int i = 0; i < n; ++i) s += fabs(rA[i]);
        fin = s / nf;
    } while (++it < c.maxIter && !conv(fin));
}

static void launchCoarsest(GamgHierarchy& H, const SolverCtl& ctl)
{
    GLevel& g = H.L.back();
    CoarsestArgs ca{g.addr.n, g.addr.nF, g.addr.l, g.addr.u, g.d, g.up, g.src, g.corr, H.coarsestWork, ctl.tol, ctl.relTol, 1000};
    kCoarsestPCG<<<1, 1, 0, curStream()>>>(ca); CK(cudaGetLastError());
}
} // namespace gf
#include "mixedmg.cuh"
namespace gf {
// f(hierarchy) with the low-precision levels of H for ctl.cyclePrecision
template<class F> static void withMixed(GamgHierarchy& H, const SolverCtl& ctl, F f) { if (ctl.cyclePrecision == 8) f(*H.m8); else if (ctl.cyclePrecision == 16) f(*H.m16); else f(*H.m32); }
template<class C> static void buildMixed(std::shared_ptr<MHier<C>>& h, const GamgHierarchy& H, const LduAddr& a0)
{
    if (h) return;
    h = std::make_shared<MHier<C>>();
    h->L.resize(H.L.size() - 1);
    for (size_t k = 0; k < h->L.size(); ++k) { const bool pads = k < H.I.size() && H.I[k].nPads; mixedPattern(h->L[k], k ? H.L[k].addr : a0, pads ? H.I[k].pads.p : nullptr, pads ? H.I[k].nPads : 0); }
    h->Kd = int(h->L.size());
    for (int k = h->Kd - 1; k >= 1; --k) if (h->L[k].n <= DENSE_MAX) h->Kd = k;
    if (h->Kd < int(h->L.size())) h->inv.alloc(size_t(h->L[h->Kd].n) * h->L[h->Kd].n);
}
static void prepareMixedLevels(GamgHierarchy& H, const SolverCtl& ctl, const LduAddr& a0)
{
    if (ctl.cyclePrecision == 8) buildMixed(H.m8, H, a0); else if (ctl.cyclePrecision == 16) buildMixed(H.m16, H, a0); else buildMixed(H.m32, H, a0);
}

static void prepareFloatRows(GamgHierarchy& H, const SolverCtl& ctl) { withMixed(H, ctl, [&](auto& mh) { mh.L[0].a.alloc(mh.L[0].o.n); }); }

// ---------------------------------------------------------------- sliding mesh
void OFSolvers::enableSliding(const Mesh& base, const std::vector<int>& regular, const SolverCtl& ctl)
{
    sliding = true; regularFace.alloc(regular.size()); regularUp.alloc(regular.size());
    H[0].reset(); H[1] = buildHierarchy(base, ctl, true, &regular);
    GamgHierarchy& h = *H[1]; size_t k = 1; while (k < h.L.size() && h.L[k].addr.n > DENSE_MAX) ++k;
    if (k >= h.L.size() - (h.L.size() > 2)) k = h.L.size() - 1;
    if (h.L[k].addr.n > DENSE_MAX) throw std::runtime_error("GAMG on a sliding mesh: the coarsest level is too large for the dense solve");
    if (k + 1 == h.L.size()) h.L.emplace_back();   // the cycle ends at level k; nothing uses this one
    h.I.resize(k + 1);
}
// entries (cell, other) of I from n keys (cell << 32 | other), each a contribution source[i] of the finer level
static void interfaceEntries(InterfaceLevel& I, DArray<unsigned long long>& key, DArray<int>& head, int n)
{
    auto pol = thrust::cuda::par(thrustMemory()).on(curStream());
    unsigned long long* k = key; int* g = I.g;
    thrust::stable_sort_by_key(pol, k, k + n, g);
    head.alloc(n + 1); int* h = head;
    forEach(n + 1, [=] __device__(long i) { h[i] = i < n && (i == 0 || k[i] != k[i - 1]); });
    I.n = thrust::reduce(pol, h, h + n);
    thrust::exclusive_scan(pol, h, h + n + 1, h);
    I.cell.alloc(I.n); I.other.alloc(I.n); I.up.alloc(I.n); I.gS.alloc(I.n + 1); int *c = I.cell, *o = I.other, *gS = I.gS; const int nU = I.n;
    forEach(n, [=] __device__(long i) { if (h[i + 1] == h[i]) return; const int e = h[i]; c[e] = int(k[i] >> 32); o[e] = int(k[i] & 0xffffffffu); gS[e] = int(i); });
    forEach(1, [=] __device__(long) { gS[nU] = n; });
}
void OFSolvers::updateSliding(int n, const int* face, const int* owner, const int* neighbour)
{
    static DArray<unsigned long long> key; static DArray<int> head, bad;
    GamgHierarchy& h = *H[1]; auto pol = thrust::cuda::par(thrustMemory()).on(curStream()); bad.alloc(1); bad.zero(); int* nBad = bad; bool rows = true;
    for (size_t k = 0; k < h.I.size(); ++k) {
        InterfaceLevel& I = h.I[k]; const int m = k ? h.I[k - 1].n : 2 * n; key.alloc(m); I.g.alloc(m); unsigned long long* K = key; int* g = I.g;
        if (k == 0) forEach(m, [=] __device__(long i) { const int e = int(i / 2); const unsigned long long a = i & 1 ? neighbour[e] : owner[e], b = i & 1 ? owner[e] : neighbour[e]; K[i] = a << 32 | b; g[i] = face[e]; });
        else { const int *c = h.I[k - 1].cell, *o = h.I[k - 1].other, *mp = h.L[k].map; forEach(m, [=] __device__(long i) { K[i] = (unsigned long long)mp[c[i]] << 32 | (unsigned long long)mp[o[i]]; g[i] = int(i); }); }
        interfaceEntries(I, key, head, m);
        if (k == 0 || k + 1 == h.I.size()) continue;   // the mesh level has its own pattern, the last one is solved directly
        if (!I.nRow) { rows = false; continue; }
        const int *c = I.cell, *row = I.row, *cap = I.cap, *id = I.rowId; int* run = I.run; const int nE = I.n, nR = I.nRow;
        thrust::lower_bound(pol, c, c + nE, row, row + nR, run);
        forEach(1, [=] __device__(long) { run[nR] = nE; });
        forEach(nE, [=] __device__(long e) { const int r = id[c[e]]; if (r < 0 || e - run[r] >= cap[r]) atomicAdd(nBad, 1); });
    }
    if (!rows || bad.download()[0]) {   // (again) with room for three times the entries of this position
        for (size_t k = 1; k + 1 < h.I.size(); ++k) {
            InterfaceLevel& I = h.I[k]; const int nC = h.L[k].addr.n;
            std::vector<int> count(nC, 0), id(nC, -1), row, cap, run{0}, pads(nC + 1, 0);
            for (int c : I.cell.download()) ++count[c];
            if (I.nRow) { const auto r0 = I.row.download(), c0 = I.cap.download(); for (size_t i = 0; i < r0.size(); ++i) id[r0[i]] = c0[i]; }   // never less than before
            for (int c = 0; c < nC; ++c) {
                const int had = id[c]; id[c] = -1; pads[c + 1] = pads[c];
                if (!count[c] && had < 0) continue;
                id[c] = int(row.size()); row.push_back(c); cap.push_back(std::max(had, 3 * count[c] + 6)); run.push_back(run.back() + count[c]); pads[c + 1] += cap.back();
            }
            I.nRow = int(row.size()); I.nPads = pads[nC]; I.row.upload(row); I.rowId.upload(id); I.cap.upload(cap); I.run.upload(run); I.pads.upload(pads);
        }
        CK(cudaDeviceSynchronize()); h.m8.reset(); h.m16.reset(); h.m32.reset();
    }
    h.moved = true;
}
// columns of the interface entries in the rows with room for them
static void interfaceColumns(const InterfaceLevel& I, const int* rs, int* col, int16_t* off)
{
    const int *row = I.row, *cap = I.cap, *run = I.run, *other = I.other;
    forEach(I.nRow, [=] __device__(long r) {
        const int c = row[r], n = run[r + 1] - run[r];
        for (int i = 0, q = rs[c + 1] - cap[r]; i < cap[r]; ++i, ++q) {
            const int j = i < n ? other[run[r] + i] : c; const long dl = long(j) - c;
            col[q] = j; off[q] = dl > INT16_MIN && dl <= INT16_MAX ? int16_t(dl) : int16_t(INT16_MIN);
        }
    });
}
void OFSolvers::prepareSlidingLevels(const SolverCtl& ctl)
{
    GamgHierarchy& h = *H[1];
    prepareMixedLevels(h, ctl, a0); prepareCG(ctl);
    if (h.moved) withMixed(h, ctl, [&](auto& mh) {
        mixedPattern(mh.L[0], a0);
        for (size_t k = 1; k + 1 < h.I.size(); ++k) {
            interfaceColumns(h.I[k], mh.L[k].rs, mh.L[k].col, mh.L[k].off);
        }
    });
    h.moved = false;
    if (coefsFitFloat) prepareFloatRows(h, ctl);
}

// GAMGSolver::scale: field = sf*field + (source - sf*A field)/D, sf = (field.source)/stabilise(field.A field)
static void gamgScale(const LduView& A, double* field, double* Acf, const double* source, double* sc)
{
    lduAmul(A, field, Acf);
    devSum<2>(A.n, [=] __device__(long i, double* a) { a[0] += field[i] * source[i]; a[1] += field[i] * Acf[i]; }, sc);
    forEach(A.n, [=] __device__(long i) {
        const double s1 = sc[1];
        const double sf = sc[0] / (s1 >= 0 ? s1 + VSMALL : s1 - VSMALL);
        field[i] = sf * field[i] + (source[i] - sf * Acf[i]) / A.d[i];
    });
}

void OFSolvers::gamg(const LduView& A, const double* b, double* psi, const SolverCtl& ctl, SolveState* st, bool dir, bool reuseMatrix, bool reuseCoarse, bool warm)
{
    GamgHierarchy& H_ = hierarchy(dir, ctl);
    auto& L = H_.L;
    const int K = int(L.size()) - 1;                  // number of coarse levels; coarsest = K
    double *Ap = Apsi, *res = r, *corr0 = rA, *sc = scal;
    const LoopCtl lc = loopCtl(ctl, 1);
    auto lv = [&](int k) { return view(L[k].addr, L[k].d, L[k].up, nullptr, coloured); };
    const bool cheby = ctl.smoother == "Chebyshev", mixed = usesMixedCycle(ctl);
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
    const bool rows32 = mixed && coefsFitFloat; FloatRows R{};
    float* D = mixed && ctl.cycleCG && ctl.cycleGuess ? guess : nullptr;   // accumulates the change of psi
    if (rows32) withMixed(H_, ctl, [&](auto& mh) { auto& l0 = mh.L[0]; R = {l0.rs, l0.col, l0.off, l0.a}; });
    // conjugate gradients on the correction in FP32: A e = r, psi += e at the end. For solves that reduce the residual by a few orders at most.
    const bool cg32 = ctl.cgPrecision == 32 && rows32 && ctl.cycleCG && ctl.relTol >= 1e-3; const float *rowDel = nullptr, *rowD = nullptr; float *E = cgE, *r32 = cgR, *q32 = cgQ32;
    if (cg32) withMixed(H_, ctl, [&](auto& mh) { rowDel = mh.L[0].del; rowD = mh.L[0].d; });
    auto apply32 = [=] __device__(const float* x, long c) {   // row c of A x, as the cycle: differences, and the row sum
        const float xc = x[c]; float t = rowDel[c] * rowD[c] * xc;
        for (int k = R.rs[c]; k < R.rs[c + 1]; ++k) { const int q = R.off[k], j = q != INT16_MIN ? int(c) + q : R.col[k]; t += R.a[k] * (x[j] - xc); }
        return t;
    };
    deviceWhile([&](CondHandle h) {
    if (mixed && !reuseCoarse) withMixed(H_, ctl, [&](auto& mh) { mixedFill(mh.L[0], A, chebyBound, rows32); });   // first: the residual uses its rows
    if (!mixed) normFactor(A, b, psi, Ap, res);   // finestResidual = source - Apsi
    else {   // the same, keeping the row sums (in rA) and A psi for a following solve with this matrix and psi
        double* rowSum = corr0; const int n = A.n;
        devSum<1>(n, [=] __device__(long i, double* a) { a[0] += psi[i]; }, sc);
        devSum<2>(n, [=] __device__(long i, double* a) {
            double ax, sum;
            if (warm) { ax = Ap[i]; sum = rowSum[i]; } else { if (rows32) floatAmulRow(R, A.d, psi, int(i), ax, sum); else lduAmulSumRow(A, psi, int(i), ax, sum); Ap[i] = ax; rowSum[i] = sum; }
            const double t = sum * (sc[0] / n), ri = b[i] - ax; res[i] = ri;
            a[0] += fabs(ax - t) + fabs(b[i] - t); a[1] += fabs(ri);
        }, sc + 1);
    }
    // coarse matrices (agglomerateMatrix, symmetric): diag = sum fine diag (cells ascending) + 2*upper (internal faces ascending)
    int Kc = K; if (mixed) withMixed(H_, ctl, [&](auto& mh) { Kc = mh.Kd; });   // last level of the cycle
    if (sliding && !reuseCoarse) {
        double* ru = regularUp; const int* rf = regularFace; const double* up = A.up;
        forEach(regularUp.n, [=] __device__(long i) { ru[i] = up[rf[i]]; });
        for (int k = 0; k <= Kc; ++k) {
            InterfaceLevel& I = H_.I[k]; const double* f = k ? H_.I[k - 1].up.p : up; double* u = I.up; const int *gS = I.gS, *g = I.g;
            forEach(I.n, [=] __device__(long e) { double s = 0; for (int q = gS[e]; q < gS[e + 1]; ++q) s += f[g[q]]; u[e] = s; });
        }
    }
    if (!reuseCoarse) for (int k = 1; k <= Kc; ++k) {
        const double* fd = k == 1 ? A.d : L[k - 1].d.p;
        const double* fu = k > 1 ? L[k - 1].up.p : sliding ? regularUp.p : A.up;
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
    if (usesDic(ctl.smoother)) {
        if (!reuseMatrix) dicReciprocalD(a0, A, rD);
        if (!reuseCoarse) for (int k = 1; k <= K; ++k) dicReciprocalD(L[k].addr, view(L[k].addr, L[k].d, L[k].up, nullptr, coloured), L[k].rD);
    }
    if (cheby && !mixed) {
        if (!reuseMatrix) prepareChebyshev(A, rD, chebyBound, chebyFineNb.p, chebyFineCoef.p);
        if (!reuseCoarse) for (int k = 1; k <= K; ++k)
            prepareChebyshev(lv(k), L[k].rD, L[k].chebyBound, L[k].chebyNb.p, L[k].chebyCoef.p);
    }
    if (mixed && !reuseCoarse) withMixed(H_, ctl, [&](auto& mh) {
        for (int k = 1; k < Kc; ++k) mixedFill(mh.L[k], lv(k), L[k].chebyBound, false, sliding ? InterfaceRows{H_.I[k].rowId, H_.I[k].run, H_.I[k].up} : InterfaceRows{});
        if (Kc < K) { if (sliding) denseInverse(lv(Kc), mh.L[Kc].d, mh.inv, H_.I[Kc].n, H_.I[Kc].cell, H_.I[Kc].other, H_.I[Kc].up); else denseInverse(lv(Kc), mh.L[Kc].d, mh.inv); }
    });
    kLoopStart<<<1, 1, 0, curStream()>>>(sc, st, lc, h);
    if (mixed && ctl.cycleCG) {
        double* s = cgS;
        if (cg32) {
            if (!D) { forEach(A.n, [=] __device__(long i) { E[i] = 0; r32[i] = float(res[i]); }); forEach(1, [=] __device__(long) { s[3] = 0; }); }
            else {
                float* P = cgP;
                devSum<2>(A.n, [=] __device__(long i, double* a) { const float q = apply32(D, i); q32[i] = q; a[0] += double(D[i]) * q; a[1] += D[i] * res[i]; }, s + 1);
                devSum<1>(A.n, [=] __device__(long i, double* a) {
                    const float al = s[1] != 0 ? float(s[2] / s[1]) : 0.0f, ri = float(res[i] - double(al) * q32[i]);
                    P[i] = D[i]; E[i] = al * D[i]; r32[i] = ri; a[0] += fabsf(ri);
                }, sc);
                forEach(1, [=] __device__(long) { s[3] = s[1] != 0; });
                kLoopGuess<<<1, 1, 0, curStream()>>>(sc, st, lc, h);
            }
        }
        else if (!D) forEach(1, [=] __device__(long) { s[3] = 0; });
        else {   // the earlier correction, scaled to minimise the energy norm of the error, is the first search direction
            float* P = cgP; double* Q = cgQ;
            devSum<2>(A.n, [=] __device__(long i, double* a) {
                double q, sum; if (rows32) floatAmulRow(R, A.d, D, int(i), q, sum); else lduAmulSumRow(A, D, int(i), q, sum);
                Q[i] = q; a[0] += D[i] * q; a[1] += D[i] * res[i];
            }, s + 1);
            devSum<1>(A.n, [=] __device__(long i, double* a) {
                const double al = s[1] != 0 ? s[2] / s[1] : 0.0, dx = al * Q[i], ri = res[i] - dx;
                P[i] = D[i]; D[i] = float(al * D[i]); psi[i] += al * P[i]; Ap[i] += dx; res[i] = ri; a[0] += fabs(ri);
            }, sc);
            forEach(1, [=] __device__(long) { s[3] = s[1] != 0; });   // (the matrix is negative definite)
            kLoopGuess<<<1, 1, 0, curStream()>>>(sc, st, lc, h);
        }
    }
    }, [&](CondHandle h) {
        // ---- V-cycle (nPreSweeps 0)
        if (cg32) {   // as below
            const float* z = nullptr; withMixed(H_, ctl, [&](auto& mh) { mixedCycle(A, H_, mh, chebyBound.p, ctl, (const float*)r32, nullptr, sc); z = mh.L[0].x; });
            float* P = cgP; double* s = cgS;
            devSum<1>(A.n, [=] __device__(long i, double* a) { if (s[3] != 0) a[0] += double(z[i] * q32[i]); }, s);
            forEach(A.n, [=] __device__(long i) { P[i] = s[3] != 0 && s[1] != 0 ? z[i] - float(s[0] / s[1]) * P[i] : z[i]; });
            devSum<2>(A.n, [=] __device__(long i, double* a) { const float q = apply32(P, i); q32[i] = q; a[0] += double(P[i] * q); a[1] += double(P[i] * r32[i]); }, s + 1);
            devSum<1>(A.n, [=] __device__(long i, double* a) {
                const float al = s[1] != 0 ? float(s[2] / s[1]) : 0.0f, ri = r32[i] - al * q32[i]; E[i] += al * P[i]; r32[i] = ri; a[0] += double(fabsf(ri));
            }, sc);
            forEach(1, [=] __device__(long) { s[3] = 1; });
            kLoopStep<<<1, 1, 0, curStream()>>>(sc, st, lc, h);
            return;
        }
        if (mixed && ctl.cycleCG) {
            // flexible CG: z = cycle(r); p = z - (z.q_old)/(p_old.q_old) p; q = A p; psi += (p.r)/(p.q) p. Ap follows psi.
            const float* z = nullptr; withMixed(H_, ctl, [&](auto& mh) { mixedCycle(A, H_, mh, chebyBound.p, ctl, res, nullptr, sc); z = mh.L[0].x; });
            float* P = cgP; double *Q = cgQ, *s = cgS;   // s: z.q_old, p.q, p.r, whether there is a p_old
            devSum<1>(A.n, [=] __device__(long i, double* a) { if (s[3] != 0) a[0] += z[i] * Q[i]; }, s);
            forEach(A.n, [=] __device__(long i) { P[i] = s[3] != 0 && s[1] != 0 ? z[i] - float(s[0] / s[1]) * P[i] : z[i]; });
            devSum<2>(A.n, [=] __device__(long i, double* a) {
                double q, sum; if (rows32) floatAmulRow(R, A.d, P, int(i), q, sum); else lduAmulSumRow(A, P, int(i), q, sum);
                Q[i] = q; a[0] += P[i] * q; a[1] += P[i] * res[i];
            }, s + 1);
            devSum<1>(A.n, [=] __device__(long i, double* a) {
                const double al = s[1] != 0 ? s[2] / s[1] : 0.0, dx = al * Q[i], ri = res[i] - dx;
                psi[i] += al * P[i]; if (D) D[i] += float(al * P[i]); Ap[i] += dx; res[i] = ri; a[0] += fabs(ri);
            }, sc);
            forEach(1, [=] __device__(long) { s[3] = 1; });
            kLoopStep<<<1, 1, 0, curStream()>>>(sc, st, lc, h);
            return;
        }
        if (mixed) withMixed(H_, ctl, [&](auto& mh) { mixedCycle(A, H_, mh, chebyBound.p, ctl, res, psi, sc); });
        else {
        restrictTo(1, res);
        for (int k = 1; k < K; ++k) restrictTo(k + 1, L[k].src);
        launchCoarsest(H_, ctl);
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
        }
        // ---- residual
        devSum<1>(A.n, [=] __device__(long i, double* a) {
            double ax, sum; if (rows32) floatAmulRow(R, A.d, psi, int(i), ax, sum); else ax = lduAmulRow(A, psi, int(i));
            const double ri = b[i] - ax; if (mixed) Ap[i] = ax; res[i] = ri; a[0] += fabs(ri); }, sc);
        kLoopStep<<<1, 1, 0, curStream()>>>(sc, st, lc, h);
    });
    // res and Ap follow psi for a following solve with this matrix
    if (cg32) forEach(A.n, [=] __device__(long i) { psi[i] += double(E[i]); Ap[i] = b[i] - double(r32[i]); if (D) D[i] = E[i]; });
}

} // namespace gf
