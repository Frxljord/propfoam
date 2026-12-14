// motion.cu: the moving mesh entirely on the GPU. At startup every stored rotor position is turned into a
// compact bundle in device memory (coupled faces, interface boundary faces, corrected faces, level ordering of
// the Gauss-Seidel sweeps). Each time step the mesh and all addressing are assembled from the static base mesh
// and one bundle by device kernels: no files, no host mesh, no host-device transfer of mesh data.
#include "gpumover.cuh"
#include "simple.cuh"

#include <thrust/execution_policy.h>
#include <thrust/scan.h>

#include <chrono>
#include <cmath>

namespace gf {

// the same in host memory, for caches too large for the device: uploaded when its step comes
struct HostPosition {
    NccPosition p;
    std::vector<int> fwd, bwd, fwdStart, bwdStart;
    double uncovered = 0;
    std::vector<FaceCore> cCore, bCore;
    void dropDerived()
    {
        auto take = [](std::vector<FaceGeo>& from, std::vector<FaceCore>& to) {
            to.reserve(from.size());
            for (const FaceGeo& x : from) to.push_back({{x.S[0], x.S[1], x.S[2]}, {x.C[0], x.C[1], x.C[2]}, x.swept});
            std::vector<FaceGeo>().swap(from);
        };
        take(p.cGeo, cCore); take(p.bGeo, bCore);
    }
    size_t bytes() const
    {
        return (p.cSlot.size() + p.cOwn.size() + p.cNei.size() + p.bCell.size() + p.corrSlot.size() + fwd.size() + bwd.size()) * sizeof(int)
             + (p.cGeo.size() + p.bGeo.size() + p.corrGeo.size()) * sizeof(FaceGeo) + (cCore.size() + bCore.size()) * sizeof(FaceCore);
    }
    void upload(GpuPosition& q) const
    {
        q.cSlot.upload(p.cSlot); q.cOwn.upload(p.cOwn); q.cNei.upload(p.cNei); q.cGeo.upload(p.cGeo);
        q.bCell.upload(p.bCell); q.bGeo.upload(p.bGeo); q.corrSlot.upload(p.corrSlot); q.corrGeo.upload(p.corrGeo);
        q.cCore.upload(cCore); q.bCore.upload(bCore);
        q.fwd.upload(fwd); q.bwd.upload(bwd); q.fwdStart = fwdStart; q.bwdStart = bwdStart; q.uncovered = uncovered;
    }
};

struct GpuMotion {
    std::vector<GpuPosition> pos;                  // file 1..nStored, all resident on the device ...
    std::vector<HostPosition> host;                // ... or, if they do not fit, in host memory
    GpuPosition current;                           // the streamed position
    std::unique_ptr<GpuMover> mover;               // ... or computed on the device step by step
    bool stream = false;
    bool derive = false;                           // positions hold FaceCore; the rest is recomputed
    int nReg = 0, nBold = 0, nBaseI = 0, nBaseF = 0;
    DArray<int> regular, own, nei;                 // base mesh
    DArray<int8_t> rot;
    DArray<double> Sf, Cf, cv, magSf, w, dc, ndc, C, sweptReg, sweptB;
    DArray<int> cursor;                            // work
    LduAddr spare;                                 // addressing being assembled; swapped with the solver's
    // --coloured: one colouring that is valid at every rotor position, instead of a sweep order per position
    bool coloured = false;
    DArray<int> colour, colourOrder; std::vector<int> colourStart;
};

// GF_MOTION_PROFILE=1: time spent in each part of the per-step mesh update, printed at exit
struct PhaseTimer {
    const bool on = std::getenv("GF_MOTION_PROFILE") != nullptr;
    std::vector<std::pair<std::string, double>> total; int calls = 0;
    std::chrono::steady_clock::time_point last;
    void start() { if (!on) return; CK(cudaDeviceSynchronize()); last = std::chrono::steady_clock::now(); ++calls; }
    void lap(const char* name)
    {
        if (!on) return;
        CK(cudaDeviceSynchronize());
        const auto now = std::chrono::steady_clock::now();
        const double s = std::chrono::duration<double>(now - last).count(); last = now;
        for (auto& t : total) if (t.first == name) { t.second += s; return; }
        total.push_back({name, s});
    }
    ~PhaseTimer() { if (on) for (auto& t : total) std::printf("  motion %-22s %7.2f ms/step\n", t.first.c_str(), 1e3 * t.second / calls); }
};
static PhaseTimer motionTimer;
void motionLap(const char* name) { motionTimer.lap(name); }

namespace {
struct Rotation {
    double o[3], a[3], c, s;
    __device__ void apply(const double* p, double* q, bool vector) const
    {
        double r[3];
        for (int d = 0; d < 3; ++d) r[d] = vector ? p[d] : p[d] - o[d];
        const double x[3] = {a[1] * r[2] - a[2] * r[1], a[2] * r[0] - a[0] * r[2], a[0] * r[1] - a[1] * r[0]};
        const double k = (1 - c) * (a[0] * r[0] + a[1] * r[1] + a[2] * r[2]);
        for (int d = 0; d < 3; ++d) { q[d] = c * r[d] + s * x[d] + k * a[d]; if (!vector) q[d] += o[d]; }
    }
};

// cells sorted by dependency level (cells ascending within a level)
std::vector<int> levelOrder(const std::vector<int>& level, std::vector<int>& start)
{
    int n = 0;
    for (int v : level) n = std::max(n, v + 1);
    start.assign(n + 1, 0);
    for (int v : level) ++start[v + 1];
    for (int i = 0; i < n; ++i) start[i + 1] += start[i];
    std::vector<int> fill(start.begin(), start.end() - 1), order(level.size());
    for (int c = 0; c < int(level.size()); ++c) order[fill[level[c]]++] = c;
    return order;
}

// Greedy colouring that stays valid however the rotor is turned. Cells of one side of the sliding interface can
// meet any cell of the other side, so stationary interface cells only take even colours and rotating ones only odd.
std::vector<int> slidingColouring(const Mesh& b, const std::vector<int>& regular)
{
    const int n = b.nCells;
    std::vector<int> parity(n, -1);
    for (int f = 0; f < b.nInternalFaces; ++f) {
        const int o = b.owner[f], v = b.neighbour[f];
        if (b.zoneCell[o] != b.zoneCell[v]) { parity[o] = b.zoneCell[o] ? 1 : 0; parity[v] = b.zoneCell[v] ? 1 : 0; }
    }
    std::vector<int> start(n + 1, 0);
    for (int f : regular) { ++start[b.owner[f] + 1]; ++start[b.neighbour[f] + 1]; }
    for (int c = 0; c < n; ++c) start[c + 1] += start[c];
    std::vector<int> fill(start.begin(), start.end() - 1), nb(start[n]);
    for (int f : regular) { nb[fill[b.owner[f]]++] = b.neighbour[f]; nb[fill[b.neighbour[f]]++] = b.owner[f]; }
    std::vector<int> colour(n, -1);
    for (int c = 0; c < n; ++c) {
        unsigned long long used = 0;
        for (int q = start[c]; q < start[c + 1]; ++q) if (colour[nb[q]] >= 0) used |= 1ull << colour[nb[q]];
        int k = 0;
        while (k < 64 && ((used >> k & 1) || (parity[c] >= 0 && (k & 1) != parity[c]))) ++k;
        if (k == 64) throw std::runtime_error("sliding colouring: more than 64 colours");
        colour[c] = k;
    }
    return colour;
}

void exclusiveScan(int* p, long n)
{
    thrust::exclusive_scan(thrust::cuda::par.on(curStream()), p, p + n, p);
}
} // namespace

bool Simple::gpuMotionPossible() const
{
    if (!sliding || !pressureSolve || std::getenv("GF_CPU_MOTION")) return false;
    for (const SolverCtl* c : {&cfg.solU, &cfg.solK, &cfg.solOmega, &cfg.solGamma, &cfg.solUFinal, &cfg.solKFinal, &cfg.solOmegaFinal, &cfg.solGammaFinal})
        if (c->name == "GAMG") return false;
    return true;
}

void Simple::prepareGpuMotion()
{
    const auto t0 = std::chrono::steady_clock::now();
    const SlidingMesh& s = *sliding;
    const Mesh& b = s.base();
    auto g = std::make_shared<GpuMotion>();
    g->nReg = int(s.regular().size()); g->nBold = b.nBFaces(); g->nBaseI = b.nInternalFaces; g->nBaseF = b.nFaces;
    const int nC = b.nCells, nPos = s.nStored(), nReg = g->nReg;
    const bool online = moverMode != MoverMode::Precompute;
    if (online && !s.ownMover()) throw std::runtime_error("--mover online/background needs gpufoam's own mover (unset GF_OF13_MOVER)");
    if (!online) std::printf("GPU motion: precomputing %d mesh positions into GPU memory\n", nPos);
    std::fflush(stdout);
    size_t freeBefore, total; CK(cudaMemGetInfo(&freeBefore, &total));
    g->regular.upload(s.regular()); g->own.upload(b.owner); g->nei.upload(b.neighbour);
    g->rot.upload(std::vector<int8_t>(s.faceRotating().begin(), s.faceRotating().end()));
    g->Sf.upload(b.Sf); g->Cf.upload(b.Cf); g->cv.upload(b.corrVec); g->magSf.upload(b.magSf); g->w.upload(b.weights);
    g->dc.upload(b.deltaCoeffs); g->ndc.upload(b.nonOrthDeltaCoeffs); g->C.upload(b.C);
    g->sweptReg.upload(s.sweptRegular()); g->sweptB.upload(s.sweptBoundary());
    g->coloured = ofs.coloured;
    if (g->coloured) {
        const std::vector<int> col = slidingColouring(b, s.regular());
        g->colour.upload(col);
        g->colourOrder.upload(levelOrder(col, g->colourStart));
        std::printf("GPU motion: coloured sweeps, %zu colours valid at every rotor position (no sweep order stored)\n", g->colourStart.size() - 1);
    }
    const bool coloured = g->coloured;
    g->derive = s.ownMover() && !std::getenv("GF_STORE_DERIVED");
    if (g->derive) std::printf("GPU motion: weights, delta coefficients and correction vectors are recomputed on the GPU\n");
    const int batch = 24;
    for (int first = 0; !online && first < nPos; first += batch) {
        const int n = std::min(batch, nPos - first);
        std::vector<NccPosition> P(n);
        std::vector<std::vector<int>> fwd(n), bwd(n), fs(n), bs(n);
        std::string error;
#pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < n; ++i) {
            try {
                P[i] = s.load(first + i + 1);
                if (coloured) continue;                // the sweeps follow the colours: no per-position order
                const NccPosition& p = P[i];
                const int nCp = int(p.cSlot.size()), nI = nReg + nCp;
                std::vector<int> l(nI), u(nI);
                for (int f = 0, k = 0, r = 0; f < nI; ++f) {
                    if (k < nCp && p.cSlot[k] == f) { l[f] = p.cOwn[k]; u[f] = p.cNei[k]; ++k; }
                    else { const int bf = s.regular()[r++]; l[f] = b.owner[bf]; u[f] = b.neighbour[bf]; }
                }
                std::vector<int> fl(nC, 0), bl(nC, 0);
                for (int f = 0; f < nI; ++f) fl[u[f]] = std::max(fl[u[f]], fl[l[f]] + 1);
                for (int f = nI - 1; f >= 0; --f) bl[l[f]] = std::max(bl[l[f]], bl[u[f]] + 1);
                fwd[i] = levelOrder(fl, fs[i]); bwd[i] = levelOrder(bl, bs[i]);
            } catch (const std::exception& e) {
#pragma omp critical
                error = e.what();
            }
        }
        if (!error.empty()) throw std::runtime_error(error);
        for (int i = 0; i < n; ++i) {
            HostPosition h;
            h.p = std::move(P[i]);
            if (int(h.p.bCell.size()) != m.nB - g->nBold) throw std::runtime_error("NCC: number of interface boundary faces changed between positions");
            h.fwd = std::move(fwd[i]); h.bwd = std::move(bwd[i]); h.fwdStart = std::move(fs[i]); h.bwdStart = std::move(bs[i]);
            double open = 0;
            for (int j = 0; j < s.nInterface(); ++j) { const double* S = h.p.bGeo[j].S; open += std::sqrt(S[0] * S[0] + S[1] * S[1] + S[2] * S[2]); }
            h.uncovered = open / s.interfaceArea();
            if (g->derive) h.dropDerived();
            if (first == 0 && i == 0) {
                // keep them on the device only if they leave room for the solver and AMGX
                const double need = double(h.bytes()) * nPos;
                g->stream = std::getenv("GF_STREAM_MOTION") || need > 0.5 * double(freeBefore);
                std::printf("GPU motion: %.1f GB for all positions, %.1f GB free on the GPU: %s\n", need / 1e9, freeBefore / 1e9,
                            g->stream ? "keeping them in host memory, one upload per step" : "keeping them on the GPU");
                if (g->stream) g->host.reserve(nPos); else g->pos.reserve(nPos);
            }
            if (g->stream) g->host.push_back(std::move(h));
            else { g->pos.emplace_back(); h.upload(g->pos.back()); }
        }
        std::printf("GPU motion: position %d/%d loaded\n", first + n, nPos);
        std::fflush(stdout);
    }
    if (online) {
        g->mover = std::make_unique<GpuMover>(s, coloured);
        g->mover->prime(s.fileOf(position + 1), g->current);
        if (int(g->current.bCell.n) != m.nB - g->nBold) throw std::runtime_error("NCC: number of interface boundary faces changed between positions");
        const bool background = moverMode == MoverMode::Background;
        if (background) g->mover->start(s.fileOf(position + 1));
        std::printf("GPU motion: mesh positions computed on the GPU during the run, %s\n",
                    background ? "in the background, one step ahead" : "each when its step needs it");
    }
    CK(cudaDeviceSynchronize());
    size_t freeAfter; CK(cudaMemGetInfo(&freeAfter, &total));
    gpu = g;
    std::printf("GPU motion: ready in %.1f s, %.2f GB of GPU memory\n",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), (double(freeBefore) - double(freeAfter)) / 1e9);
}

// the mesh at `position`, assembled on the device
void Simple::assembleOnGpu()
{
    GpuMotion& g = *gpu;
    const int file = sliding->fileOf(position);
    motionTimer.start();
    if (g.stream) g.host[file - 1].upload(g.current);   // the previous step's kernels have finished (synchronised below)
    if (g.mover) {
        if (moverMode == MoverMode::Background) g.mover->take(file, g.current);
        else g.mover->compute(file, g.current);
    }
    motionTimer.lap(g.mover ? "mover" : "upload position");
    GpuPosition& P = g.stream || g.mover ? g.current : g.pos[file - 1];
    const int nC = m.nC, nB = m.nB, nReg = g.nReg, nBold = g.nBold, nBaseI = g.nBaseI, nBaseF = g.nBaseF;
    const int nCp = int(P.cSlot.n), nI = nReg + nCp, nF = nI + nB;
    DeviceMesh& d = dmesh;
    d.own.alloc(nF); d.nei.alloc(nI); d.mrfFace.alloc(nF);
    d.Sf.alloc(3 * size_t(nF)); d.Cf.alloc(3 * size_t(nF)); d.cv.alloc(3 * size_t(nF));
    d.magSf.alloc(nF); d.w.alloc(nF); d.dc.alloc(nF); d.ndc.alloc(nF);
    faceBase.alloc(nF); meshPhi.alloc(nF);

    Rotation R;
    const double angle = sliding->angleOfFile(file);
    for (int k = 0; k < 3; ++k) { R.o[k] = sliding->origin()[k]; R.a[k] = sliding->axis()[k]; }
    R.c = std::cos(angle); R.s = std::sin(angle);

    int *own = d.own, *nei = d.nei, *base = faceBase;
    double *Sf = d.Sf, *Cf = d.Cf, *cv = d.cv, *mag = d.magSf, *w = d.w, *dc = d.dc, *ndc = d.ndc, *swept = meshPhi, *C = d.C;
    const int *bOwn = g.own, *bNei = g.nei, *reg = g.regular, *slot = P.cSlot, *cOwn = P.cOwn, *cNei = P.cNei, *bCell = P.bCell;
    const int8_t* rot = g.rot;
    const double *sSf = g.Sf, *sCf = g.Cf, *scv = g.cv, *smag = g.magSf, *sw = g.w, *sdc = g.dc, *sndc = g.ndc, *sC = g.C, *sreg = g.sweptReg, *sbnd = g.sweptB;
    const FaceGeo *cGeo = P.cGeo, *bGeo = P.bGeo;
    const FaceCore *cCore = P.cCore, *bCore = P.bCore;
    const bool derive = g.derive;
    // cell centres first: the recomputed interface geometry needs those of this position
    const int8_t* zone = d.zone;
    forEach(nC, [=] __device__(long c) {
        if (!zone[c]) return;                      // stationary cells never change
        const double p[3] = {sC[c], sC[nC + c], sC[2 * size_t(nC) + c]};
        double q[3]; R.apply(p, q, false);
        for (int k = 0; k < 3; ++k) C[size_t(k) * nC + c] = q[k];
    });

    // face of the base mesh: rigid rotation
    auto copyFace = [=] __device__(int to, int f) {
        double S[3], X[3], K[3], q[3];
        for (int k = 0; k < 3; ++k) { S[k] = sSf[size_t(k) * nBaseF + f]; X[k] = sCf[size_t(k) * nBaseF + f]; K[k] = scv[size_t(k) * nBaseF + f]; }
        if (rot[f]) {
            R.apply(S, q, true); for (int k = 0; k < 3; ++k) S[k] = q[k];
            R.apply(X, q, false); for (int k = 0; k < 3; ++k) X[k] = q[k];
            R.apply(K, q, true); for (int k = 0; k < 3; ++k) K[k] = q[k];
        }
        for (int k = 0; k < 3; ++k) { Sf[size_t(k) * nF + to] = S[k]; Cf[size_t(k) * nF + to] = X[k]; cv[size_t(k) * nF + to] = K[k]; }
        mag[to] = smag[f]; w[to] = sw[f]; dc[to] = sdc[f]; ndc[to] = sndc[f];
        base[to] = f;
    };
    // face computed by OpenFOAM-13
    auto ofFace = [=] __device__(int to, const FaceGeo& x) {
        for (int k = 0; k < 3; ++k) { Sf[size_t(k) * nF + to] = x.S[k]; Cf[size_t(k) * nF + to] = x.C[k]; cv[size_t(k) * nF + to] = x.k[k]; }
        mag[to] = sqrt(x.S[0] * x.S[0] + x.S[1] * x.S[1] + x.S[2] * x.S[2]);
        w[to] = x.w; dc[to] = x.dc; ndc[to] = x.ndc; swept[to] = x.swept;
    };
    // interface face from its core: the formulas of mover.cpp. n < 0: boundary face of cell o
    auto coreFace = [=] __device__(int to, const FaceCore& x, int o, int n) {
        const double area = sqrt(x.S[0] * x.S[0] + x.S[1] * x.S[1] + x.S[2] * x.S[2]);
        double nf[3], delta[3], len2 = 0, nd = 0, down = 0, up = 0;
        for (int k = 0; k < 3; ++k) {
            const double Po = C[size_t(k) * nC + o], Pn = n >= 0 ? C[size_t(k) * nC + n] : x.C[k];
            nf[k] = x.S[k] / area;
            delta[k] = Pn - Po;
            len2 += delta[k] * delta[k]; nd += nf[k] * delta[k];
            down += nf[k] * (x.C[k] - Po); up += nf[k] * (Pn - x.C[k]);
        }
        const double len = sqrt(len2);
        for (int k = 0; k < 3; ++k) { Sf[size_t(k) * nF + to] = x.S[k]; Cf[size_t(k) * nF + to] = x.C[k]; }
        mag[to] = area; swept[to] = x.swept;
        if (n >= 0) {
            const double c = 1.0 / fmax(nd, 0.05 * len);
            w[to] = fabs(up) / (fabs(down) + fabs(up) + 1e-300); dc[to] = 1.0 / len; ndc[to] = c;
            for (int k = 0; k < 3; ++k) cv[size_t(k) * nF + to] = nf[k] - c * delta[k];
        } else {
            const double c = 1.0 / fmax(fabs(nd), 0.05 * len);
            w[to] = 1.0; dc[to] = c; ndc[to] = c;
            for (int k = 0; k < 3; ++k) cv[size_t(k) * nF + to] = 0.0;
        }
    };
    forEach(nI, [=] __device__(long f) {
        int lo = 0, hi = nCp;                      // coupled faces before slot f
        while (lo < hi) { const int mid = (lo + hi) / 2; if (slot[mid] < f) lo = mid + 1; else hi = mid; }
        if (lo < nCp && slot[lo] == f) {
            own[f] = cOwn[lo]; nei[f] = cNei[lo]; base[f] = -1;
            if (derive) coreFace(int(f), cCore[lo], cOwn[lo], cNei[lo]); else ofFace(int(f), cGeo[lo]);
        }
        else { const int i = int(f) - lo, bf = reg[i]; own[f] = bOwn[bf]; nei[f] = bNei[bf]; copyFace(int(f), bf); swept[f] = sreg[i]; }
    });
    forEach(nB, [=] __device__(long j) {
        const int to = nI + int(j);
        if (j < nBold) { own[to] = bOwn[nBaseI + j]; copyFace(to, nBaseI + int(j)); swept[to] = sbnd[j]; }
        else {
            own[to] = bCell[j - nBold]; base[to] = -1;
            if (derive) coreFace(to, bCore[j - nBold], bCell[j - nBold], -1); else ofFace(to, bGeo[j - nBold]);
        }
    });
    const int* corrSlot = P.corrSlot; const FaceGeo* corrGeo = P.corrGeo;
    forEach(P.corrSlot.n, [=] __device__(long j) { ofFace(corrSlot[j], corrGeo[j]); });
    int8_t* mrf = d.mrfFace; double* yB = d.yB; const double* y = d.y;
    forEach(nF, [=] __device__(long f) {
        mrf[f] = f < nI ? (zone[own[f]] || zone[nei[f]]) : (f < nI + nBold ? zone[own[f]] : 0);
    });
    forEach(nB - nBold, [=] __device__(long j) { yB[nBold + j] = y[own[nI + nBold + j]]; });
    const double rDt = 1.0 / cfg.deltaT;
    forEach(nF, [=] __device__(long f) { swept[f] = swept[f] * rDt; });

    motionTimer.lap("face geometry");
    // ---- addressing: cell -> faces, matrix rows, LDU
    LduAddr& a = g.spare;
    a.n = nC; a.nF = nI;
    d.cf.alloc(size_t(nF) + nI); d.colIdx.alloc(2 * size_t(nI)); d.nzFace.alloc(2 * size_t(nI)); d.nzUp.alloc(2 * size_t(nI));
    a.ownStart.alloc(nC + 1); a.loStart.alloc(nC + 1); a.loFace.alloc(nI);
    int *cfs = d.cfs, *cf = d.cf, *row = d.rowStart, *ownS = a.ownStart, *loS = a.loStart, *loF = a.loFace;
    g.cursor.alloc(nC + 1);
    int* cur = g.cursor;
    d.cfs.zero(); d.rowStart.zero(); a.ownStart.zero(); a.loStart.zero();
    forEach(nF, [=] __device__(long f) {
        atomicAdd(&cfs[own[f]], 1);
        if (f < nI) { atomicAdd(&cfs[nei[f]], 1); atomicAdd(&row[own[f]], 1); atomicAdd(&row[nei[f]], 1); atomicAdd(&ownS[own[f]], 1); atomicAdd(&loS[nei[f]], 1); }
    });
    exclusiveScan(cfs, nC + 1); exclusiveScan(row, nC + 1); exclusiveScan(ownS, nC + 1); exclusiveScan(loS, nC + 1);
    g.cursor.copyFrom(d.cfs);
    cur = g.cursor;
    forEach(nF, [=] __device__(long f) {
        cf[atomicAdd(&cur[own[f]], 1)] = int(f);
        if (f < nI) cf[atomicAdd(&cur[nei[f]], 1)] = int(f);
    });
    int *col = d.colIdx, *nz = d.nzFace; int8_t* nzUp = d.nzUp;
    forEach(nC, [=] __device__(long c) {
        const int s = cfs[c], e = cfs[c + 1];
        for (int i = s + 1; i < e; ++i) {          // ascending face index per cell
            const int v = cf[i]; int j = i - 1;
            while (j >= s && cf[j] > v) { cf[j + 1] = cf[j]; --j; }
            cf[j + 1] = v;
        }
        int r = row[c], l = loS[c];
        for (int i = s; i < e; ++i) {
            const int f = cf[i];
            if (f >= nI) break;
            const bool upper = own[f] == c;
            col[r] = upper ? nei[f] : own[f]; nz[r] = f; nzUp[r] = upper; ++r;
            if (!upper) loF[l++] = f;
        }
    });
    motionTimer.lap("cell-face addressing");
    a.l.alloc(nI); a.u.alloc(nI);
    CK(cudaMemcpyAsync(a.l.p, d.own.p, size_t(nI) * sizeof(int), cudaMemcpyDeviceToDevice, curStream()));
    CK(cudaMemcpyAsync(a.u.p, d.nei.p, size_t(nI) * sizeof(int), cudaMemcpyDeviceToDevice, curStream()));
    if (g.coloured) {
        a.colour.copyFrom(g.colour); a.colourOrder.copyFrom(g.colourOrder); a.colourStart = g.colourStart;
    }
    a.fwdOrder.copyFrom(P.fwd); a.bwdOrder.copyFrom(P.bwd);
    if (!g.coloured) {
        a.fwdLevelStart = P.fwdStart; a.bwdLevelStart = P.bwdStart;
        a.nFwdLevels = int(P.fwdStart.size()) - 1; a.nBwdLevels = int(P.bwdStart.size()) - 1;
        a.maxFwdWidth = a.maxBwdWidth = 0;
        for (int k = 0; k < a.nFwdLevels; ++k) a.maxFwdWidth = std::max(a.maxFwdWidth, P.fwdStart[k + 1] - P.fwdStart[k]);
        for (int k = 0; k < a.nBwdLevels; ++k) a.maxBwdWidth = std::max(a.maxBwdWidth, P.bwdStart[k + 1] - P.bwdStart[k]);
        a.dFwdLevelStart.upload(a.fwdLevelStart); a.dBwdLevelStart.upload(a.bwdLevelStart);
    }

    d.view.nI = nI; d.view.nF = nF;
    d.view.own = d.own; d.view.nei = d.nei; d.view.cf = d.cf; d.view.colIdx = d.colIdx; d.view.nzFace = d.nzFace; d.view.nzUp = d.nzUp;
    d.view.Sf = d.Sf; d.view.magSf = d.magSf; d.view.Cf = d.Cf; d.view.w = d.w; d.view.dc = d.dc; d.view.ndc = d.ndc; d.view.cv = d.cv;
    d.view.mrfFace = d.mrfFace;
    CK(cudaDeviceSynchronize());
    m = d.view;
    motionTimer.lap("sweep order copy");

    // the host mesh keeps only the sizes current
    movingMesh->nInternalFaces = nI; movingMesh->nFaces = nF;
    for (auto& p : movingMesh->patches) p.start = nI + p.bstart;
    ofs.rebind(a);
    sliding->stats.nCouples = nCp; sliding->stats.uncovered = P.uncovered;
    motionTimer.lap("solver objects");
    if (std::getenv("GF_MOTION_CHECK")) checkGpuMesh();
    // everything has been copied out of g.current: the next position can be computed while this step is solved
    if (g.mover && moverMode == MoverMode::Background) g.mover->start(sliding->fileOf(position + 1));
}

void Simple::moverReport() const
{
    if (!gpu || !gpu->mover || !gpu->mover->computed) return;
    const GpuMover& g = *gpu->mover;
    const double n = double(g.computed);
    std::printf("GPU mover: %.2f ms per position (interface geometry %.2f, sweep order %.2f)",
                1e3 * g.computeSeconds / n, 1e3 * g.geometrySeconds / n, 1e3 * g.orderSeconds / n);
    if (moverMode == MoverMode::Background) std::printf("; solver waited %.2f ms per step for it", 1e3 * g.waitSeconds / n);
    std::printf("\n");
}

// compare the device assembly with the host construction of the same position
void Simple::checkGpuMesh()
{
    Mesh h;
    sliding->setPosition(position, h);
    CK(cudaDeviceSynchronize());
    long bad = 0; double worst = 0;
    auto ints = [&](const auto& dev, const auto& host, const char* name) {
        const auto v = dev.download(); long n = v.size() == host.size() ? 0 : 1;
        for (size_t i = 0; i < std::min(v.size(), host.size()); ++i) n += long(v[i]) != long(host[i]);
        if (n) std::printf("  mismatch %s: %ld (sizes %zu %zu)\n", name, n, v.size(), host.size());
        bad += n;
    };
    auto reals = [&](const DArray<double>& dev, const std::vector<double>& host, const char* name) {
        const auto v = dev.download();
        if (v.size() != host.size()) { std::printf("  size mismatch %s: %zu %zu\n", name, v.size(), host.size()); ++bad; return; }
        double e = 0; for (size_t i = 0; i < v.size(); ++i) e = std::max(e, std::fabs(v[i] - host[i]));
        if (e > 1e-14) std::printf("  difference %s: %g\n", name, e);
        worst = std::max(worst, e);
    };
    ints(dmesh.own, h.owner, "owner"); ints(dmesh.nei, h.neighbour, "neighbour");
    ints(dmesh.cfs, h.cellFaceStart, "cellFaceStart"); ints(dmesh.cf, h.cellFaces, "cellFaces");
    ints(dmesh.rowStart, h.rowStart, "rowStart"); ints(dmesh.colIdx, h.colIdx, "colIdx"); ints(dmesh.nzFace, h.nzFace, "nzFace");
    ints(dmesh.nzUp, h.nzUpper, "nzUpper"); ints(dmesh.mrfFace, h.mrfFace, "mrfFace"); ints(faceBase, sliding->baseFace(), "baseFace");
    reals(dmesh.Sf, h.Sf, "Sf"); reals(dmesh.magSf, h.magSf, "magSf"); reals(dmesh.Cf, h.Cf, "Cf"); reals(dmesh.C, h.C, "C");
    reals(dmesh.w, h.weights, "weights"); reals(dmesh.dc, h.deltaCoeffs, "deltaCoeffs"); reals(dmesh.ndc, h.nonOrthDeltaCoeffs, "nonOrthDeltaCoeffs");
    reals(dmesh.cv, h.corrVec, "corrVec"); reals(dmesh.yB, h.yB, "yB"); reals(meshPhi, sliding->meshFlux(cfg.deltaT), "meshPhi");
    LduAddr a;
    a.build(h.nCells, std::vector<int>(h.owner.begin(), h.owner.begin() + h.nInternalFaces), h.neighbour);
    const LduAddr& q = ofs.addr();
    ints(q.l, a.l.download(), "ldu.l"); ints(q.u, a.u.download(), "ldu.u"); ints(q.ownStart, a.ownStart.download(), "ownStart");
    ints(q.loStart, a.loStart.download(), "loStart"); ints(q.loFace, a.loFace.download(), "loFace");
    if (!gpu->coloured) { ints(q.fwdOrder, a.fwdOrder.download(), "fwdOrder"); ints(q.bwdOrder, a.bwdOrder.download(), "bwdOrder"); }
    else {
        const auto col = q.colour.download();
        long same = 0;
        for (int f = 0; f < h.nInternalFaces; ++f) same += col[h.owner[f]] == col[h.neighbour[f]];
        if (same) std::printf("  %ld faces join two cells of one colour\n", same);
        bad += same;
    }
    std::printf("GPU mesh check, step %ld: %ld integer mismatches, largest real difference %.3g\n", position, bad, worst);
}

// the half turn of a 180-degree symmetric rotor: renumber the solution so that the stored positions repeat
void Simple::relabel()
{
    DArray<int> cp, bp;
    cp.upload(cfg.cellPerm); bp.upload(cfg.bfacePerm);
    DArray<double> tmp;
    auto permute = [&](DArray<double>& a, const DArray<int>& perm) {
        if (!a.n) return;
        const long n = long(perm.n); const int nComp = int(a.n / perm.n);
        tmp.copyFrom(a);
        const double* s = tmp; double* d = a; const int* q = perm;
        forEach(n, [=] __device__(long i) { for (int c = 0; c < nComp; ++c) d[c * n + q[i]] = s[c * n + i]; });
    };
    for (Field* f : {&U, &p, &k, &omega, &nut, &gam}) { permute(f->in, cp); permute(f->b, bp); permute(f->ref, bp); permute(f->vf, bp); }
    for (auto* a : {&U0, &U00, &k0, &k00, &om0, &om00, &ga0, &ga00, &Pklim, &fdTilda}) permute(*a, cp);
    permute(Ub0, bp); permute(Ub00, bp);
    CK(cudaDeviceSynchronize());
}

} // namespace gf
