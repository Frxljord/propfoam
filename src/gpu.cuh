// gpu.cuh: device buffers, launch helpers and reductions.
#pragma once
#include <future>
#include <cuda/iterator>
#include <cub/cub.cuh>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <map>
#include <vector>

#define CK(x)                                                                                          \
    do {                                                                                               \
        cudaError_t e_ = (x);                                                                          \
        if (e_ != cudaSuccess) {                                                                       \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorString(e_), __FILE__, __LINE__, #x); \
            std::abort();                                                                              \
        }                                                                                              \
    } while (0)

namespace gf {

// Stream all work is issued to. It is switched while a device-side loop body is being captured.
inline cudaStream_t& curStream() { static thread_local cudaStream_t s = cudaStreamPerThread; return s; }
inline bool capturing()
{
    cudaStreamCaptureStatus st; CK(cudaStreamIsCapturing(curStream(), &st));
    return st == cudaStreamCaptureStatusActive;
}

template<class T>
struct DArray {
    T* p = nullptr; size_t n = 0, cap = 0;
    DArray() = default;
    explicit DArray(size_t n_) { alloc(n_); }
    DArray(const DArray&) = delete;
    DArray& operator=(const DArray&) = delete;
    DArray(DArray&& o) noexcept : p(o.p), n(o.n), cap(o.cap) { o.p = nullptr; o.n = o.cap = 0; }
    DArray& operator=(DArray&& o) noexcept { free(); p = o.p; n = o.n; cap = o.cap; o.p = nullptr; o.n = o.cap = 0; return *this; }
    ~DArray() { free(); }
    // contents are undefined afterwards. The buffer is reused when it is large enough (moving meshes change
    // size slightly every step); one that has to grow gets some headroom.
    void alloc(size_t n_)
    {
        if (n_ > cap || !n_) { const size_t want = cap ? n_ + n_ / 32 : n_; free(); if (want) CK(cudaMalloc(&p, want * sizeof(T))); cap = want; }
        n = n_;
    }
    void free() { if (p) cudaFree(p); p = nullptr; n = cap = 0; }
    void zero() { if (n) CK(cudaMemsetAsync(p, 0, n * sizeof(T), curStream())); }
    void upload(const std::vector<T>& h) { if (h.size() != n) alloc(h.size()); if (n) CK(cudaMemcpy(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice)); }
    void upload(const T* h, size_t m) { if (m != n) alloc(m); if (n) CK(cudaMemcpy(p, h, n * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> download() const { std::vector<T> h(n); if (n) CK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }
    void copyFrom(const DArray& o) { if (o.n != n) alloc(o.n); if (n) CK(cudaMemcpyAsync(p, o.p, n * sizeof(T), cudaMemcpyDeviceToDevice, curStream())); }
    operator T*() const { return p; }
};

constexpr int TPB = 256;
inline int nblk(long n) { return int((n + TPB - 1) / TPB); }

// grid-stride free, one element per thread
#define FOR_N(i, n)                                   \
    const long i = long(blockIdx.x) * blockDim.x + threadIdx.x; \
    if (i >= (n)) return;

template<class F>
__global__ void kForEach(long n, F f) { FOR_N(i, n); f(i); }
template<class F>
inline void forEach(long n, F f) { if (n > 0) { kForEach<<<nblk(n), TPB, 0, curStream()>>>(n, f); CK(cudaGetLastError()); } }


// ---- fused elementwise work + K sums, deterministic (fixed grid, fixed-order combine), one host sync.
// f(i, acc): may write arrays and must add its contributions into acc[0..K).
constexpr int RED_BLOCKS = 1024;
template<int K, class F>
__global__ void kForEachSum(long n, F f, double* part)
{
    __shared__ double sh[K][TPB];
    double acc[K];
    for (int k = 0; k < K; ++k) acc[k] = 0.0;
    for (long i = long(blockIdx.x) * TPB + threadIdx.x; i < n; i += long(gridDim.x) * TPB) f(i, acc);
    for (int k = 0; k < K; ++k) sh[k][threadIdx.x] = acc[k];
    __syncthreads();
    for (int s = TPB / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) for (int k = 0; k < K; ++k) sh[k][threadIdx.x] += sh[k][threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) for (int k = 0; k < K; ++k) part[size_t(blockIdx.x) * K + k] = sh[k][0];
}
template<int K>
__global__ void kCombine(int nb, const double* part, double* out)
{
    __shared__ double sh[K][TPB];
    double acc[K];
    for (int k = 0; k < K; ++k) acc[k] = 0.0;
    for (int b = threadIdx.x; b < nb; b += TPB) for (int k = 0; k < K; ++k) acc[k] += part[size_t(b) * K + k];
    for (int k = 0; k < K; ++k) sh[k][threadIdx.x] = acc[k];
    __syncthreads();
    for (int s = TPB / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) for (int k = 0; k < K; ++k) sh[k][threadIdx.x] += sh[k][threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) for (int k = 0; k < K; ++k) out[k] = sh[k][0];
}
struct SumBuf {
    DArray<double> part, out; double* host = nullptr;
    SumBuf() { part.alloc(size_t(RED_BLOCKS) * 8); out.alloc(8); CK(cudaMallocHost(&host, 8 * sizeof(double))); }
};
SumBuf& SB();
template<int K, class F>
inline void forEachSum(long n, F f, double* res)
{
    static_assert(K <= 8, "K <= 8");
    SumBuf& b = SB();
    const int nb = int(std::min<long>(RED_BLOCKS, std::max<long>(1, (n + TPB - 1) / TPB)));
    kForEachSum<K><<<nb, TPB, 0, curStream()>>>(n, f, b.part.p);
    kCombine<K><<<1, TPB, 0, curStream()>>>(nb, b.part.p, b.out.p);
    CK(cudaMemcpyAsync(b.host, b.out.p, K * sizeof(double), cudaMemcpyDeviceToHost, curStream()));
    CK(cudaStreamSynchronize(curStream()));
    for (int k = 0; k < K; ++k) res[k] = b.host[k];
}
// K sums into device memory (no host synchronisation)
template<int K, class F>
inline void devSum(long n, F f, double* out)
{
    SumBuf& b = SB();
    const int nb = int(std::min<long>(RED_BLOCKS, std::max<long>(1, (n + TPB - 1) / TPB)));
    kForEachSum<K><<<nb, TPB, 0, curStream()>>>(n, f, b.part.p);
    kCombine<K><<<1, TPB, 0, curStream()>>>(nb, b.part.p, out);
}
// CUDA graph replay of a launch sequence without host synchronisation: record() is captured on first use,
// then replayed. The graph bakes in pointers and scalar arguments, so the key must identify both. Inside an
// enclosing capture, record() is simply recorded into it.
template<class Key>
class GraphCache {
public:
    template<class F> void run(const Key& k, F record)
    {
        if (capturing()) { record(); return; }
        auto it = g_.find(k);
        if (it == g_.end()) {
            CK(cudaStreamBeginCapture(curStream(), cudaStreamCaptureModeRelaxed));
            record();
            cudaGraph_t gr; CK(cudaStreamEndCapture(curStream(), &gr));
            cudaGraphExec_t ex; CK(cudaGraphInstantiate(&ex, gr, 0)); CK(cudaGraphDestroy(gr));
            it = g_.emplace(k, ex).first;
        }
        CK(cudaGraphLaunch(it->second, curStream()));
    }
    // forget all recorded graphs (what they were recorded for has changed)
    // Destroying a graph takes milliseconds of host time, so it happens on a second thread while this one
    // carries on. The caller must have synchronised: no graph may still be running.
    void clear()
    {
        if (dying_.valid()) dying_.get();
        if (g_.empty()) return;
        std::vector<cudaGraphExec_t> old;
        for (auto& [k, e] : g_) old.push_back(e);
        g_.clear();
        int device; CK(cudaGetDevice(&device));
        dying_ = std::async(std::launch::async, [old = std::move(old), device] {
            cudaSetDevice(device);
            for (auto e : old) cudaGraphExecDestroy(e);
        });
    }
    ~GraphCache()
    {
        if (dying_.valid()) dying_.get();
        for (auto& [k, e] : g_) cudaGraphExecDestroy(e);
    }
private:
    std::map<Key, cudaGraphExec_t> g_;
    std::future<void> dying_;
};

// Device-side while loop (conditional graph node), usable only while capturing.
//   init(h): records the work before the loop; its last kernel sets the initial condition with
//            cudaGraphSetConditional(h, ...)
//   body(h): records one loop iteration; its last kernel sets whether to run another one
using CondHandle = cudaGraphConditionalHandle;
template<class Init, class Body>
void deviceWhile(Init init, Body body)
{
    static thread_local std::vector<cudaStream_t> pool;   // one capture stream per nesting depth
    static thread_local int depth = 0;
    cudaStream_t s = curStream();
    cudaStreamCaptureStatus st; cudaGraph_t g; const cudaGraphNode_t* deps; size_t nd;
    CK(cudaStreamGetCaptureInfo(s, &st, nullptr, &g, nullptr, nullptr, nullptr));
    if (st != cudaStreamCaptureStatusActive) throw std::runtime_error("deviceWhile: not capturing");
    CondHandle h; CK(cudaGraphConditionalHandleCreate(&h, g, 0, cudaGraphCondAssignDefault));
    init(h);
    CK(cudaStreamGetCaptureInfo(s, &st, nullptr, &g, &deps, nullptr, &nd));
    cudaGraphNodeParams p{};
    p.type = cudaGraphNodeTypeConditional;
    p.conditional.handle = h; p.conditional.type = cudaGraphCondTypeWhile; p.conditional.size = 1;
    cudaGraphNode_t node; CK(cudaGraphAddNode(&node, g, deps, nullptr, nd, &p));
    CK(cudaStreamUpdateCaptureDependencies(s, &node, nullptr, 1, cudaStreamSetCaptureDependencies));
    if (int(pool.size()) <= depth) { cudaStream_t b; CK(cudaStreamCreateWithFlags(&b, cudaStreamNonBlocking)); pool.push_back(b); }
    cudaStream_t b = pool[depth++];
    CK(cudaStreamBeginCaptureToGraph(b, p.conditional.phGraph_out[0], nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed));
    curStream() = b;
    body(h);
    curStream() = s; --depth;
    cudaGraph_t out; CK(cudaStreamEndCapture(b, &out));
}

// read k doubles from device memory (one synchronisation)
inline void readDev(const double* d, double* h, int k)
{
    SumBuf& b = SB();
    CK(cudaMemcpyAsync(b.host, d, k * sizeof(double), cudaMemcpyDeviceToHost, curStream()));
    CK(cudaStreamSynchronize(curStream()));
    for (int i = 0; i < k; ++i) h[i] = b.host[i];
}
template<class F>
inline double sum1(long n, F f) { double r; forEachSum<1>(n, [=] __device__(long i, double* a) { a[0] += f(i); }, &r); return r; }

// reductions (deterministic for fixed n: CUB device reduce)
struct Reducer {
    DArray<char> tmp; DArray<double> out;
    Reducer() { out.alloc(4); }
    template<class It, class Op>
    double reduce(It in, long n, Op op, double init)
    {
        size_t bytes = 0;
        CK(cub::DeviceReduce::Reduce(nullptr, bytes, in, out.p, n, op, init));
        if (bytes > tmp.n) tmp.alloc(bytes * 2);
        size_t b2 = tmp.n;
        CK(cub::DeviceReduce::Reduce(tmp.p, b2, in, out.p, n, op, init));
        double h; CK(cudaMemcpy(&h, out.p, sizeof(double), cudaMemcpyDeviceToHost));
        return h;
    }
    template<class It> double sum(It in, long n) { return reduce(in, n, cuda::std::plus<double>{}, 0.0); }
    template<class It> double max(It in, long n) { return reduce(in, n, MaxOp{}, -1e308); }
    template<class It> double min(It in, long n) { return reduce(in, n, MinOp{}, 1e308); }
    struct MaxOp { __device__ __host__ double operator()(double a, double b) const { return a > b ? a : b; } };
    struct MinOp { __device__ __host__ double operator()(double a, double b) const { return a < b ? a : b; } };
};
Reducer& R();

// transform iterator helper: sum of f(i), i in [0,n)
template<class F>
struct IdxFn {
    F f;
    __device__ double operator()(long i) const { return f(i); }
};
template<class F>
inline auto mapIt(F f) { return cuda::make_transform_iterator(cuda::counting_iterator<long>(0), IdxFn<F>{f}); }

template<class F> inline double sumOf(long n, F f) { return R().sum(mapIt(f), n); }
template<class F> inline double maxOf(long n, F f) { return R().max(mapIt(f), n); }
template<class F> inline double minOf(long n, F f) { return R().min(mapIt(f), n); }

struct Timer {
    cudaEvent_t a, b;
    Timer() { cudaEventCreate(&a); cudaEventCreate(&b); }
    ~Timer() { cudaEventDestroy(a); cudaEventDestroy(b); }
    void start() { cudaEventRecord(a); }
    double stop() { cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b); return ms * 1e-3; }
};

} // namespace gf
