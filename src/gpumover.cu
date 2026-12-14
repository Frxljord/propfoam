// gpumover.cu: the sliding-interface mover on the device. It follows mover.cpp step for step (the face overlap
// itself is the same code, mover.hpp), with every sum taken in the same order, so both give the same mesh to
// round-off.
#include "gpumover.cuh"
#include "mover.hpp"

#include <chrono>
#include <cstdio>

namespace gf {

namespace {

struct Pair { int r, s; V3 S, centre; double flux; };
struct Bins { const int *start[3], *bins[3]; };

__device__ inline V3 turnAbout(const V3& p, const V3& o, const V3& axis, double c, double s, bool vector)
{
    const V3 r = vector ? p : sub(p, o);
    const V3 q = add(add(mul(c, r), mul(s, cross(axis, r))), mul((1 - c) * dot(axis, r), axis));
    return vector ? q : add(q, o);
}

template<class T>
__device__ inline int lowerBound(const T* a, int n, T v)
{
    int lo = 0, hi = n;
    while (lo < hi) { const int mid = (lo + hi) / 2; if (a[mid] < v) lo = mid + 1; else hi = mid; }
    return lo;
}

// stator faces to test against rotor face F in bin (i, j) of its range [i0..] x [j0..]. A pair that shares
// several bins is reported only in the first one.
template<class Fn>
__device__ inline void forCandidates(const BinGrid& grid, const Face2& F, int i0, int j0, int i, int j, const Bins& B,
                                     const Face2* stator, Fn fn)
{
    const bool cyl = F.surf == 2;
    const int ni = cyl ? BinGrid::NT : BinGrid::ND, nj = cyl ? BinGrid::NZ : BinGrid::ND;
    const size_t c = size_t(((i % ni) + ni) % ni) * nj + j;
    for (int q = B.start[F.surf][c]; q < B.start[F.surf][c + 1]; ++q) {
        const int s = B.bins[F.surf][q];
        int s0, s1, t0, t1; grid.range(stator[s], s0, s1, t0, t1);
        if (j != (j0 > t0 ? j0 : t0)) continue;
        int first;
        if (!cyl) first = i0 > s0 ? i0 : s0;
        else {
            const int into = (((i0 - s0) % ni) + ni) % ni;
            first = into <= s1 - s0 ? i0 : i0 + (((s0 - i0) % ni) + ni) % ni;
        }
        P2 a[8];
        if (i == first && boxesOverlap(a, F, stator[s])) fn(s);
    }
}

// one dependency level: write it down and queue the cells whose last prerequisite it was
__global__ void kLevel(int L, const int* bounds, int* queue, int* tail, int* degree, int* level,
                       const int* upS, const int* upC, const int* extraUp, const int* extraUpCell)
{
    const int first = bounds[L], last = bounds[L + 1];
    for (int i = first + int(blockIdx.x * blockDim.x + threadIdx.x); i < last; i += int(gridDim.x * blockDim.x)) {
        const int c = queue[i];
        level[c] = L;
        auto release = [&](int v) { if (atomicSub(&degree[v], 1) == 1) queue[atomicAdd(tail, 1)] = v; };
        for (int q = upS[c]; q < upS[c + 1]; ++q) release(upC[q]);
        for (int q = extraUp[c]; q < extraUp[c + 1]; ++q) release(extraUpCell[q]);
    }
}

} // namespace

struct GpuMoverData {
    const SlidingMesh& sliding;
    bool coloured;
    cudaStream_t stream{};
    BinGrid grid;
    double omegaSign;
    V3 origin, axis;
    int nSide, nC, nReg;
    double interfaceArea;
    // static
    DArray<Face2> rotor, stator;
    DArray<int> start[3], bins[3];
    DArray<double> C;
    DArray<int8_t> zone;
    DArray<uint64_t> regKey;                     // (owner, neighbour) of the regular faces, ascending
    DArray<int> upStart, upCell, dnStart, dnCell;   // cell neighbours through regular faces
    // work
    DArray<int> count, offset, sKey, sKeyOut, sVal, sValOut, sStart, orderVal, orderValOut;
    DArray<uint64_t> key, keyOut;
    DArray<int> found, foundAt, hit, hitAt, pairStart;
    DArray<uint64_t> candKey, candKeyOut;
    DArray<Pair> pairs, candPair;
    DArray<V3> sumR, sumS;
    DArray<double> sweptR, sweptS, open;
    DArray<char> tmp;
    DArray<int> cpUp, cpDn, neiKey, neiKeyOut, neiOwn, neiOwnOut, degree, queue, bounds, tail, level, levelOut, cellId;
    int* host = nullptr; double* hostD = nullptr;

    explicit GpuMoverData(const SlidingMesh& s) : sliding(s) {}
    ~GpuMoverData() { if (host) cudaFreeHost(host); if (hostD) cudaFreeHost(hostD); if (stream) cudaStreamDestroy(stream); }

    int readInt(const int* p)
    {
        CK(cudaMemcpyAsync(host, p, sizeof(int), cudaMemcpyDeviceToHost, curStream()));
        CK(cudaStreamSynchronize(curStream()));
        return *host;
    }
    void scratch(size_t bytes) { if (bytes > tmp.cap) tmp.alloc(bytes + bytes / 2); }
    template<class K, class V>
    void sortPairs(const K* k, K* kOut, const V* v, V* vOut, int n, int bits)
    {
        size_t bytes = 0;
        CK(cub::DeviceRadixSort::SortPairs(nullptr, bytes, k, kOut, v, vOut, n, 0, bits, curStream()));
        scratch(bytes);
        CK(cub::DeviceRadixSort::SortPairs(tmp.p, bytes, k, kOut, v, vOut, n, 0, bits, curStream()));
    }
    void sortKeys(const uint64_t* k, uint64_t* kOut, int n, int bits)
    {
        size_t bytes = 0;
        CK(cub::DeviceRadixSort::SortKeys(nullptr, bytes, k, kOut, n, 0, bits, curStream()));
        scratch(bytes);
        CK(cub::DeviceRadixSort::SortKeys(tmp.p, bytes, k, kOut, n, 0, bits, curStream()));
    }
    void scan(const int* in, int* out, int n)
    {
        size_t bytes = 0;
        CK(cub::DeviceScan::ExclusiveSum(nullptr, bytes, in, out, n, curStream()));
        scratch(bytes);
        CK(cub::DeviceScan::ExclusiveSum(tmp.p, bytes, in, out, n, curStream()));
    }
    void geometry(int file, GpuPosition& out);
    void sweepOrder(const int* upS, const int* upC, const int* extraUp, const int* extraUpCell,
                    const int* dnS, const int* extraDn, DArray<int>& order, std::vector<int>& levelStart);
    void sweepOrders(GpuPosition& out);
};

namespace {
// room for n elements with headroom, so that later positions never reallocate (cudaFree would wait for the solver)
template<class T> void size(DArray<T>& a, size_t n) { if (n > a.cap) a.alloc(n + n / 4); a.alloc(n); }
} // namespace

GpuMover::GpuMover(const SlidingMesh& s, bool coloured) : d(std::make_unique<GpuMoverData>(s))
{
    GpuMoverData& g = *d;
    const Mover* m = s.mover();
    if (!m) throw std::runtime_error("GPU mover: needs gpufoam's own mover");
    const Mesh& b = s.base();
    g.coloured = coloured;
    CK(cudaStreamCreateWithFlags(&g.stream, cudaStreamNonBlocking));
    CK(cudaMallocHost(&g.host, 64 * sizeof(int))); CK(cudaMallocHost(&g.hostD, sizeof(double)));
    g.grid = static_cast<const BinGrid&>(*m); g.omegaSign = m->omegaSign;
    g.origin = s.origin(); g.axis = s.axis();
    g.nSide = int(m->rotor.size()); g.nC = b.nCells; g.nReg = int(s.regular().size());
    g.interfaceArea = s.interfaceArea();
    g.rotor.upload(m->rotor); g.stator.upload(m->stator);
    for (int k = 0; k < 3; ++k) { g.start[k].upload(m->start[k]); g.bins[k].upload(m->bins[k]); }
    g.C.upload(b.C);
    g.zone.upload(std::vector<int8_t>(b.zoneCell.begin(), b.zoneCell.end()));
    std::vector<uint64_t> key(g.nReg);
    std::vector<int> upS(g.nC + 1, 0), dnS(g.nC + 1, 0);
    for (int i = 0; i < g.nReg; ++i) {
        const int f = s.regular()[i], o = b.owner[f], n = b.neighbour[f];
        key[i] = (uint64_t(uint32_t(o)) << 32) | uint32_t(n);
        ++upS[o + 1]; ++dnS[n + 1];
    }
    for (int c = 0; c < g.nC; ++c) { upS[c + 1] += upS[c]; dnS[c + 1] += dnS[c]; }
    std::vector<int> upC(g.nReg), dnC(g.nReg), uf(upS.begin(), upS.end() - 1), df(dnS.begin(), dnS.end() - 1);
    for (int i = 0; i < g.nReg; ++i) {
        const int f = s.regular()[i], o = b.owner[f], n = b.neighbour[f];
        upC[uf[o]++] = n; dnC[df[n]++] = o;
    }
    g.regKey.upload(key); g.upStart.upload(upS); g.upCell.upload(upC); g.dnStart.upload(dnS); g.dnCell.upload(dnC);
    CK(cudaDeviceSynchronize());
}

GpuMover::~GpuMover()
{
    if (worker.joinable()) {
        { std::lock_guard<std::mutex> l(mutex); quit = true; }
        wake.notify_all();
        worker.join();
    }
}

void GpuMoverData::geometry(int file, GpuPosition& out)
{
    const int n = nSide;
    const double angle = sliding.angleOfFile(file), turn = omegaSign * angle;
    const double ct = std::cos(turn), st = std::sin(turn), ca = std::cos(angle), sa = std::sin(angle);
    const BinGrid G = grid;
    const V3 o = origin, ax = axis;
    const Face2 *ro = rotor, *sta = stator;
    const Bins B{{start[0], start[1], start[2]}, {bins[0], bins[1], bins[2]}};

    // candidate pairs (bounding boxes overlap). A few large faces cover thousands of bins, so the search runs
    // over (rotor face, bin) items rather than over faces.
    size(count, n + 1); size(offset, n + 1); count.zero();
    int* cnt = count;
    forEach(n, [=] __device__(long r) {
        int i0, i1, j0, j1; G.range(turnFace(ro[r], turn, ct, st), i0, i1, j0, j1);
        cnt[r] = (i1 - i0 + 1) * (j1 - j0 + 1);
    });
    scan(count, offset, n + 1);
    const int nItem = readInt(offset.p + n);
    size(found, nItem + 1); size(foundAt, nItem + 1); found.zero();
    const int* itemStart = offset; int* nf = found;
    // calls fn(r, s) for every candidate of one item
    auto visit = [=] __device__(long item, auto fn) {
        const int r = lowerBound(itemStart, n + 1, int(item) + 1) - 1;
        const Face2 F = turnFace(ro[r], turn, ct, st);
        int i0, i1, j0, j1; G.range(F, i0, i1, j0, j1);
        const int local = int(item) - itemStart[r], rows = j1 - j0 + 1;
        forCandidates(G, F, i0, j0, i0 + local / rows, j0 + local % rows, B, sta, [&](int s) { fn(r, s); });
    };
    forEach(nItem, [=] __device__(long item) {
        int k = 0;
        visit(item, [&](int, int) { ++k; });
        nf[item] = k;
    });
    scan(found, foundAt, nItem + 1);
    const int nCand = readInt(foundAt.p + nItem);
    size(candKey, nCand); size(candKeyOut, nCand); size(hit, nCand + 1); size(hitAt, nCand + 1); size(candPair, nCand);
    const int* at = foundAt; uint64_t* ck = candKey;
    forEach(nItem, [=] __device__(long item) {
        int k = at[item];
        visit(item, [&](int r, int s) { ck[k++] = (uint64_t(uint32_t(r)) << 32) | uint32_t(s); });
    });
    sortKeys(candKey.p, candKeyOut.p, nCand, 48);          // by rotor face, then stator face
    const uint64_t* cand = candKeyOut;
    // clip every candidate pair (one thread each: even work), then keep those that really overlap
    int* flag = hit; Pair* cp = candPair;
    hit.zero();
    forEach(nCand, [=] __device__(long i) {
        const int r = int(cand[i] >> 32), s = int(cand[i] & 0xffffffffu);
        const Face2 F = turnFace(ro[r], turn, ct, st);
        const V3 turned = turnAbout(ro[r].S, o, ax, ca, sa, true);
        P2 a[8]; Pair q; q.r = r; q.s = s;
        if (!overlapFaces(a, F, sta[s], turned, q.S, q.centre, q.flux)) return;
        cp[i] = q; flag[i] = 1;
    });
    scan(hit, hitAt, nCand + 1);
    const int nCp = readInt(hitAt.p + nCand);
    size(pairs, nCp); size(pairStart, n + 1);
    const int* to = hitAt; Pair* pr = pairs; int* ps = pairStart;
    forEach(nCand, [=] __device__(long i) { if (flag[i]) pr[to[i]] = cp[i]; });
    forEach(n + 1, [=] __device__(long r) { ps[r] = to[lowerBound(cand, nCand, uint64_t(r) << 32)]; });

    // coupled area and swept volume per interface face, summed in the host's order
    size(sumR, n); size(sumS, n); size(sweptR, n); size(sweptS, n);
    size(sKey, nCp); size(sKeyOut, nCp); size(sVal, nCp); size(sValOut, nCp); size(sStart, n + 1);
    V3 *sR = sumR, *sS = sumS; double *wR = sweptR, *wS = sweptS;
    forEach(n, [=] __device__(long r) {
        V3 S{0, 0, 0}; double w = 0;
        for (int i = ps[r]; i < ps[r + 1]; ++i) { S = add(S, pr[i].S); w += pr[i].flux; }
        sR[r] = S; wR[r] = w;
    });
    int *sk = sKey, *sv = sVal;
    forEach(nCp, [=] __device__(long i) { sk[i] = pr[i].s; sv[i] = int(i); });
    sortPairs(sKey.p, sKeyOut.p, sVal.p, sValOut.p, nCp, 31);
    const int *sorted = sKeyOut, *which = sValOut; int* ss = sStart;
    forEach(n + 1, [=] __device__(long s) { ss[s] = lowerBound(sorted, nCp, int(s)); });
    forEach(n, [=] __device__(long s) {
        V3 S{0, 0, 0}; double w = 0;
        for (int i = ss[s]; i < ss[s + 1]; ++i) { const Pair& q = pr[which[i]]; S = add(S, q.S); w += q.flux; }
        sS[s] = S; wS[s] = w;
    });

    // wall faces: stationary side first, then rotating side
    size(out.bCell, 2 * size_t(n)); size(out.bCore, 2 * size_t(n));
    int* bCell = out.bCell; FaceCore* bCore = out.bCore;
    forEach(2 * long(n), [=] __device__(long j) {
        const bool stationary = j < n;
        const Face2& F = stationary ? sta[j] : ro[j - n];
        V3 S, orig, rel; double flux;
        if (stationary) { orig = F.S; S = add(F.S, sS[j]); rel = F.Cf; flux = wS[j]; }
        else {
            orig = turnAbout(F.S, o, ax, ca, sa, true);
            rel = sub(turnAbout(add(F.Cf, o), o, ax, ca, sa, false), o);
            S = sub(orig, sR[j - n]); flux = F.swept - wR[j - n];
        }
        if (!(mag(S) > 1e-12 * mag(orig))) S = mul(1e-12, orig);
        const V3 Cf = add(rel, o);
        bCell[j] = F.cell;
        bCore[j] = FaceCore{{S[0], S[1], S[2]}, {Cf[0], Cf[1], Cf[2]}, flux};
    });

    // coupled faces in upper-triangular order (owner, neighbour), slotted between the regular faces
    size(key, nCp); size(keyOut, nCp); size(orderVal, nCp); size(orderValOut, nCp);
    uint64_t* k = key; int* ov = orderVal;
    forEach(nCp, [=] __device__(long i) {
        const int a = ro[pr[i].r].cell, b = sta[pr[i].s].cell;
        k[i] = (uint64_t(uint32_t(a < b ? a : b)) << 32) | uint32_t(a < b ? b : a);
        ov[i] = int(i);
    });
    sortPairs(key.p, keyOut.p, orderVal.p, orderValOut.p, nCp, 64);
    size(out.cSlot, nCp); size(out.cOwn, nCp); size(out.cNei, nCp); size(out.cCore, nCp);
    const uint64_t *ko = keyOut, *rk = regKey; const int* perm = orderValOut;
    int *slot = out.cSlot, *cOwn = out.cOwn, *cNei = out.cNei; FaceCore* cCore = out.cCore;
    const int regs = nReg;
    forEach(nCp, [=] __device__(long i) {
        const Pair& q = pr[perm[i]];
        const int own = int(ko[i] >> 32), nei = int(ko[i] & 0xffffffffu);
        const double dir = own == ro[q.r].cell ? 1.0 : -1.0;
        const V3 Sf = mul(dir, q.S), Cf = add(q.centre, o);
        slot[i] = lowerBound(rk, regs, ko[i] + 1) + int(i);       // regular faces up to this cell pair
        cOwn[i] = own; cNei[i] = nei;
        cCore[i] = FaceCore{{Sf[0], Sf[1], Sf[2]}, {Cf[0], Cf[1], Cf[2]}, dir * q.flux};
    });
    out.cGeo.alloc(0); out.bGeo.alloc(0); out.corrGeo.alloc(0); out.corrSlot.alloc(0);

    size(open, 1);
    double* total = open;
    CK(cudaMemsetAsync(total, 0, sizeof(double), curStream()));
    forEach(n, [=] __device__(long j) { atomicAdd(total, std::sqrt(bCore[j].S[0] * bCore[j].S[0] + bCore[j].S[1] * bCore[j].S[1] + bCore[j].S[2] * bCore[j].S[2])); });
    CK(cudaMemcpyAsync(hostD, total, sizeof(double), cudaMemcpyDeviceToHost, curStream()));
    CK(cudaStreamSynchronize(curStream()));
    out.uncovered = *hostD / interfaceArea;
}

// Cells sorted by dependency level (cells ascending within a level), by peeling the levels off one at a time.
// Neighbours that must come later: upC[upS[c]..) through regular faces and extraUpCell[extraUp[c]..) through
// coupled faces. dnS and extraDn count the neighbours that must come first.
void GpuMoverData::sweepOrder(const int* upS, const int* upC, const int* extraUp, const int* extraUpCell,
                              const int* dnS, const int* extraDn, DArray<int>& order, std::vector<int>& levelStart)
{
    const int cells = nC;
    constexpr int BATCH = 64;                  // levels launched between two looks at the result
    size(degree, cells); size(queue, cells); size(level, cells); size(levelOut, cells);
    size(cellId, cells); size(tail, 1); size(order, cells);
    size(bounds, cells + BATCH + 2);           // level L is queue[bounds[L] .. bounds[L+1])
    int *deg = degree, *lv = level, *id = cellId, *end = tail, *q = queue, *bd = bounds;
    tail.zero(); bounds.zero();
    forEach(cells, [=] __device__(long c) {
        deg[c] = dnS[c + 1] - dnS[c] + extraDn[c + 1] - extraDn[c];
        id[c] = int(c);
        if (!deg[c]) q[atomicAdd(end, 1)] = int(c);
    });
    forEach(1, [=] __device__(long) { bd[1] = *end; });
    levelStart.assign(1, 0);
    for (int L = 0; levelStart.size() == size_t(L) + 1; L += BATCH) {
        if (L > cells) throw std::runtime_error("GPU mover: sweep ordering does not terminate");
        for (int k = L; k < L + BATCH; ++k) {
            kLevel<<<32, TPB, 0, curStream()>>>(k, bd, q, end, deg, lv, upS, upC, extraUp, extraUpCell);
            forEach(1, [=] __device__(long) { bd[k + 2] = *end; });
        }
        CK(cudaGetLastError());
        CK(cudaMemcpyAsync(host, bd + L + 1, BATCH * sizeof(int), cudaMemcpyDeviceToHost, curStream()));
        CK(cudaStreamSynchronize(curStream()));
        for (int k = 0; k < BATCH && host[k] > levelStart.back(); ++k) levelStart.push_back(host[k]);
    }
    if (levelStart.back() != cells) throw std::runtime_error("GPU mover: sweep ordering did not reach every cell");
    int bits = 1;
    while ((1 << bits) < int(levelStart.size())) ++bits;
    sortPairs(level.p, levelOut.p, cellId.p, order.p, cells, bits);
}

void GpuMoverData::sweepOrders(GpuPosition& out)
{
    const int cells = nC, nCp = int(out.cSlot.n);
    size(cpUp, cells + 1); size(cpDn, cells + 1);
    size(neiKey, nCp); size(neiKeyOut, nCp); size(neiOwn, nCp); size(neiOwnOut, nCp);
    const int *own = out.cOwn, *nei = out.cNei;
    int *up = cpUp, *dn = cpDn, *nk = neiKey, *no = neiOwn;
    // coupled faces are sorted by owner already; sort a copy by neighbour for the backward sweep
    forEach(nCp, [=] __device__(long i) { nk[i] = nei[i]; no[i] = own[i]; });
    sortPairs(neiKey.p, neiKeyOut.p, neiOwn.p, neiOwnOut.p, nCp, 31);
    const int* byNei = neiKeyOut;
    forEach(cells + 1, [=] __device__(long c) { up[c] = lowerBound(own, nCp, int(c)); dn[c] = lowerBound(byNei, nCp, int(c)); });
    sweepOrder(upStart, upCell, cpUp, out.cNei, dnStart, cpDn, out.fwd, out.fwdStart);
    sweepOrder(dnStart, dnCell, cpDn, neiOwnOut, upStart, cpUp, out.bwd, out.bwdStart);
}

void GpuMover::compute(int file, GpuPosition& out)
{
    using Clk = std::chrono::steady_clock;
    const cudaStream_t before = curStream();
    curStream() = d->stream;
    const auto t0 = Clk::now();
    d->geometry(file, out);
    CK(cudaStreamSynchronize(curStream()));
    const auto t1 = Clk::now();
    if (!d->coloured) d->sweepOrders(out);
    else { out.fwd.alloc(0); out.bwd.alloc(0); out.fwdStart.clear(); out.bwdStart.clear(); }
    CK(cudaStreamSynchronize(curStream()));
    const auto t2 = Clk::now();
    curStream() = before;
    ++computed;
    geometrySeconds += std::chrono::duration<double>(t1 - t0).count();
    orderSeconds += std::chrono::duration<double>(t2 - t1).count();
    computeSeconds += std::chrono::duration<double>(t2 - t0).count();
}

void GpuMover::prime(int file, GpuPosition& out)
{
    compute(file, out);
    compute(file, ahead);
    computed = 0; computeSeconds = geometrySeconds = orderSeconds = 0;
}

void GpuMover::loop()
{
    std::unique_lock<std::mutex> l(mutex);
    for (;;) {
        wake.wait(l, [&] { return quit || (wanted && wanted != ready && !error); });
        if (quit) return;
        const int file = wanted;
        l.unlock();
        try { compute(file, ahead); l.lock(); ready = file; }
        catch (...) { l.lock(); error = std::current_exception(); }
        wake.notify_all();
    }
}

void GpuMover::start(int file)
{
    {
        std::lock_guard<std::mutex> l(mutex);
        wanted = file; ready = 0;
    }
    if (!worker.joinable()) worker = std::thread([this] { loop(); });
    wake.notify_all();
}

void GpuMover::take(int file, GpuPosition& out)
{
    const auto t0 = std::chrono::steady_clock::now();
    std::unique_lock<std::mutex> l(mutex);
    if (wanted != file) throw std::runtime_error("GPU mover: a different position was prepared in the background");
    wake.wait(l, [&] { return ready == file || error; });
    if (error) std::rethrow_exception(error);
    std::swap(out, ahead);
    wanted = ready = 0;
    waitSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

} // namespace gf
