// GPU Farassat 1A. Every expression follows the Python reference solver operation for operation.
//
// One thread owns one (observer, face) pair and marches through the frames of a block: geometry, source
// state, time derivative, source terms and retarded-time deposition happen in registers, so no
// (times x observers x faces) intermediate arrays exist. Observer traces are accumulated atomically into
// several replicas (selected by face) to spread contention, and summed once at the end.
#include "f1a.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

thread_local std::string g_error;

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(e));
}

// Kernel error bits, reported with the reference solver's messages.
enum : int {
    E_PRESSURE = 1, E_VELOCITY = 2, E_GEOMETRY = 4, E_COINCIDE = 8,
    E_SUBSONIC = 16, E_DOPPLER = 32, E_ARRIVAL = 64, E_AREA = 128, E_NORMAL = 256, E_WINDOW = 512
};

const char* describe(int f) {
    if (f & E_WINDOW) return "Observer window overflow: a delay exceeds the ring buffer; drain more often.";
    if (f & E_PRESSURE) return "Moving surface pressure must contain only finite values.";
    if (f & E_VELOCITY) return "Fluid velocity must contain only finite values.";
    if (f & E_GEOMETRY) return "Moving surface fields must contain only finite values.";
    if (f & E_AREA) return "Moving surface face areas must be positive.";
    if (f & E_NORMAL) return "Moving surface face normals must be nonzero.";
    if (f & E_COINCIDE) return "An observer cannot coincide with a moving face centre.";
    if (f & E_SUBSONIC) return "Moving-surface Farassat 1A requires every face speed to be strictly subsonic.";
    if (f & E_DOPPLER) return "A moving face has a non-positive Doppler factor.";
    return "Moving-face arrival times must be strictly increasing. "
           "Check that the surface motion is subsonic and times are ordered.";
}

template <class T> struct V3 { T x, y, z; };
template <class T> __host__ __device__ V3<T> load3(const T* p, size_t i) { return {p[3 * i], p[3 * i + 1], p[3 * i + 2]}; }
template <class T> __host__ __device__ V3<T> operator+(V3<T> a, V3<T> b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
template <class T> __host__ __device__ V3<T> operator-(V3<T> a, V3<T> b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
template <class T> __host__ __device__ V3<T> operator*(V3<T> a, T s) { return {a.x * s, a.y * s, a.z * s}; }
template <class T> __host__ __device__ V3<T> operator/(V3<T> a, T s) { return {a.x / s, a.y / s, a.z / s}; }
template <class T> __host__ __device__ T dot(V3<T> a, V3<T> b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
template <class T> __host__ __device__ V3<T> cross(V3<T> a, V3<T> b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
template <class T> __device__ bool finite3(V3<T> a) { return isfinite(a.x) && isfinite(a.y) && isfinite(a.z); }

// Everything a kernel needs; passed by value.
template <class T> struct Params {
    int faces, observers, times, replicas;
    int window, drained;   // output ring length; bins below `drained` have been handed to the host
    bool permeable, moving, adjust, rigid, spinning, has_delay;
    T rho, c, delay, spacing, epsilon;
    V3<T> omega, axis, rot_center;
    // reference geometry
    const T *centers, *normals, *areas, *obs, *ref_distance;
    // per-time tables
    const T *t, *q, *dt, *cosine, *sine;
    // current frame block, (frames, faces[,3])
    const T *p, *u, *fc, *fn, *fa, *fv, *facc;
    // derivative history per face: 8 values = state at n-1 and n-2
    const T* hist_in;
    T* hist_out;
    // per (observer, face): previous thickness, loading, arrival
    T* prev;
    // output (2, replicas, observers, window), bin m at slot m % window
    T* out;
    int* flags;
};

template <class T> struct Geometry { V3<T> center, normal, velocity, acceleration; };

template <class T> __device__ Geometry<T> rigid_geometry(const Params<T>& P, int face, int n) {
    const V3<T> radius = load3(P.centers, face) - P.rot_center;
    const V3<T> normal = load3(P.normals, face);
    Geometry<T> g;
    if (!P.spinning) {
        g = {radius + P.rot_center, normal, {0, 0, 0}, {0, 0, 0}};
        return g;
    }
    const T cs = P.cosine[n], sn = P.sine[n];
    auto rotate = [&](V3<T> v) {
        return v * cs + cross(P.axis, v) * sn + P.axis * dot(v, P.axis) * (T(1) - cs);
    };
    const V3<T> r = rotate(radius);
    g.center = r + P.rot_center;
    g.normal = rotate(normal);
    g.velocity = cross(P.omega, r);
    g.acceleration = cross(P.omega, g.velocity);
    return g;
}

// First index with q[i] > v.
template <class T> __device__ int upper_bound(const T* q, int n, T v) {
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (q[mid] <= v) lo = mid + 1; else hi = mid;
    }
    return lo;
}

template <class T> __device__ void add_output(const Params<T>& P, T* thk, T* load, int m, T a, T b, int& flags) {
    if (m - P.drained >= P.window) {
        flags |= E_WINDOW;
        return;
    }
    const int slot = m % P.window;
    atomicAdd(thk + slot, a);
    atomicAdd(load + slot, b);
}

// MODE 0: fixed surface, uniform times. MODE 1: fixed, nonuniform. MODE 2: moving.
template <class T, int MODE, bool PERMEABLE>
__global__ void march(Params<T> P, int start, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P.faces * P.observers) return;
    const int face = idx % P.faces, o = idx / P.faces;
    const size_t F = P.faces;
    const V3<T> observer = load3(P.obs, o);
    const size_t slot = size_t(face % P.replicas) * P.observers + o;
    T* out_thk = P.out + slot * P.window;
    T* out_load = P.out + (size_t(P.replicas) * P.observers + slot) * P.window;
    int flags = 0;

    T s1[4], s2[4];  // source state (vn, L) at n-1 and n-2
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        s1[k] = P.hist_in[8 * size_t(face) + k];
        s2[k] = P.hist_in[8 * size_t(face) + 4 + k];
    }
    T prev_thk = P.prev[3 * size_t(idx)], prev_load = P.prev[3 * size_t(idx) + 1],
      prev_arrival = P.prev[3 * size_t(idx) + 2];

    // fixed-surface coefficients
    const V3<T> normal0 = load3(P.normals, face);
    const T area0 = P.areas[face];
    T coef_thk = 0, delay0 = 0, weight_lo = 0, weight_hi = 0, weight_first = 0;
    V3<T> coef_rate{0, 0, 0}, coef_load{0, 0, 0};
    long long offset = -1;
    if constexpr (MODE != 2) {
        const V3<T> d = observer - load3(P.centers, face);
        const T r = sqrt(dot(d, d));
        const V3<T> dir = d / r;
        coef_thk = area0 * P.rho / r;
        coef_rate = dir * area0 / (P.c * r);
        coef_load = dir * area0 / (r * r);
        delay0 = P.has_delay ? (r - P.ref_distance[o]) / P.c + P.delay : r / P.c;
        if constexpr (MODE == 0) {
            const T samples = (delay0 - P.epsilon) / P.spacing;
            if (samples >= T(0) && samples < T(P.times)) {
                offset = (long long)floor(samples);
                weight_hi = samples - T(offset);
                weight_lo = T(1) - weight_hi;
                weight_first = weight_hi == T(0) ? T(1) : T(0);
            }
        }
    }

    int cursor = -1;  // first query index after the previous arrival

    for (int j = 0; j < count; ++j) {
        const int n = start + j;
        const size_t at = size_t(j) * F + face;
        const T pressure = P.p[at];
        V3<T> u{0, 0, 0};
        if constexpr (PERMEABLE) u = load3(P.u, at);

        Geometry<T> g;
        T area = area0;
        if constexpr (MODE == 2) {
            if (P.rigid) {
                g = rigid_geometry(P, face, n);
            } else {
                g = {load3(P.fc, at), load3(P.fn, at), load3(P.fv, at), load3(P.facc, at)};
                if (P.fa) area = P.fa[at];
                if (!finite3(g.velocity) || !finite3(g.acceleration) || !finite3(g.center) || !finite3(g.normal) ||
                    !isfinite(area))
                    flags |= E_GEOMETRY;
                if (area <= T(0)) flags |= E_AREA;
                if (dot(g.normal, g.normal) <= T(0)) flags |= E_NORMAL;
            }
            if (!isfinite(pressure)) flags |= E_PRESSURE;
            if (PERMEABLE && !finite3(u)) flags |= E_VELOCITY;
        } else {
            g.normal = normal0;
        }

        // source state
        T state[4];
        V3<T> L;
        T surface_vn = 0;
        if constexpr (MODE == 2) surface_vn = dot(g.velocity, g.normal);
        if constexpr (PERMEABLE) {
            const T un = dot(u, g.normal);
            state[0] = un;
            const T flux = MODE == 2 ? un - surface_vn : un;
            L = {pressure * g.normal.x + P.rho * u.x * flux, pressure * g.normal.y + P.rho * u.y * flux,
                 pressure * g.normal.z + P.rho * u.z * flux};
        } else {
            state[0] = surface_vn;
            L = g.normal * pressure;
        }
        state[1] = L.x, state[2] = L.y, state[3] = L.z;

        // source-time derivative of (vn, L); includes p * dn/dt through L
        const T dt = P.dt[n];
        T rate[4];
        if (P.adjust || n < 2) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) rate[k] = (state[k] - s1[k]) / dt;
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) rate[k] = (T(3) * state[k] - T(4) * s1[k] + s2[k]) / (T(2) * dt);
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            s2[k] = s1[k];
            s1[k] = state[k];
        }
        const V3<T> Ldot{rate[1], rate[2], rate[3]};

        T thk, load, arrival = 0;
        if constexpr (MODE == 2) {
            const V3<T> d = observer - g.center;
            const T r = sqrt(dot(d, d));
            if (r <= T(0)) flags |= E_COINCIDE;
            const V3<T> dir = d / r;
            const V3<T> mach = g.velocity / P.c;
            const T mach2 = dot(mach, mach);
            if (mach2 >= T(1)) flags |= E_SUBSONIC;
            const T mr = dot(mach, dir);
            const T D = T(1) - mr;
            if (D <= T(0)) flags |= E_DOPPLER;
            const T mdot_r = dot(g.acceleration / P.c, dir);
            const T K = r * mdot_r + P.c * (mr - mach2);
            const T Lr = dot(L, dir);
            const T Ldot_r = dot(Ldot, dir);
            const T LM = dot(L, mach);
            const T D2 = D * D, D3 = D * D * D, r2 = r * r;
            thk = area * P.rho * (rate[0] / (r * D2) + state[0] * K / (r2 * D3));
            load = area * (Ldot_r / (P.c * r * D2) + (Lr - LM) / (r2 * D2) + Lr * K / (P.c * r2 * D3));
            const T delay = P.has_delay ? (r - P.ref_distance[o]) / P.c + P.delay : r / P.c;
            arrival = P.t[n] + delay;
        } else {
            thk = rate[0] * coef_thk;
            load = dot(Ldot, coef_rate) + dot(L, coef_load);
            if constexpr (MODE == 1) arrival = P.t[n] + delay0;
        }

        if constexpr (MODE == 0) {
            // output[n+offset] receives the lower weight of frame n and the upper weight of frame n-1
            if (offset >= 0) {
                const long long m = n + offset;
                if (m < P.times) {
                    const T w = n == 0 ? weight_first : weight_lo;
                    T a = w * thk, b = w * load;
                    if (n > 0) a += weight_hi * prev_thk, b += weight_hi * prev_load;
                    add_output(P, out_thk, out_load, int(m), a, b, flags);
                }
            }
        } else {
            if (n == 0) {
                // an output time exactly at the first arrival
                cursor = upper_bound(P.q, P.times, arrival);
                if (cursor > 0 && P.q[cursor - 1] == arrival) {
                    int m = cursor - 1;
                    while (m > 0 && P.q[m - 1] == arrival) --m;
                    add_output(P, out_thk, out_load, m, thk, load, flags);
                }
            } else {
                const T prev_time = P.t[n - 1];
                const T a0 = MODE == 2 ? prev_arrival : prev_time + delay0;
                const T interval = MODE == 2 ? arrival - a0 : P.t[n] - prev_time;
                if (MODE == 2 && interval <= T(0)) flags |= E_ARRIVAL;
                if (cursor < 0) cursor = upper_bound(P.q, P.times, a0);
                // outputs in (a0, arrival]; those before source index n are skipped
                while (cursor < P.times && P.q[cursor] <= arrival) {
                    if (cursor >= n) {
                        const T f = (P.q[cursor] - a0) / interval;
                        add_output(P, out_thk, out_load, cursor, (T(1) - f) * prev_thk + f * thk,
                                   (T(1) - f) * prev_load + f * load, flags);
                    }
                    ++cursor;
                }
            }
        }
        prev_thk = thk, prev_load = load, prev_arrival = arrival;
    }

    P.prev[3 * size_t(idx)] = prev_thk;
    P.prev[3 * size_t(idx) + 1] = prev_load;
    P.prev[3 * size_t(idx) + 2] = prev_arrival;
    if (o == 0) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            P.hist_out[8 * size_t(face) + k] = s1[k];
            P.hist_out[8 * size_t(face) + 4 + k] = s2[k];
        }
    }
    if (flags) atomicOr(P.flags, flags);
}

// Min/max observer-face distance over a range of frames, per (observer, face).
template <class T>
__global__ void distance_range(Params<T> P, const T* frame_centers, int start, int count, T* range) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P.faces * P.observers) return;
    const int face = idx % P.faces, o = idx / P.faces;
    const V3<T> observer = load3(P.obs, o);
    T lo = range[2 * size_t(idx)], hi = range[2 * size_t(idx) + 1];
    int flags = 0;
    for (int j = 0; j < count; ++j) {
        const V3<T> c = frame_centers ? load3(frame_centers, size_t(j) * P.faces + face)
                                      : rigid_geometry(P, face, start + j).center;
        const V3<T> d = observer - c;
        const T r = sqrt(dot(d, d));
        if (!isfinite(r)) flags |= E_GEOMETRY;
        if (r <= T(0)) flags |= E_COINCIDE;
        lo = r < lo ? r : lo;
        hi = r > hi ? r : hi;
    }
    range[2 * size_t(idx)] = lo;
    range[2 * size_t(idx) + 1] = hi;
    if (flags) atomicOr(P.flags, flags);
}

// Sum the replicas of bins [first, first + count) into total (2, observers, count) and clear them if asked.
template <class T>
__global__ void collect(T* out, int replicas, int observers, int window, int first, int count, bool clear, T* total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int length = observers * count;
    if (i >= 2 * length) return;
    const int part = i / length, o = (i % length) / count, k = (i % length) % count;
    const int bin = (first + k) % window;
    T sum = 0;
    for (int r = 0; r < replicas; ++r) {
        T* v = out + ((size_t(part) * replicas + r) * observers + o) * window + bin;
        sum += *v;
        if (clear) *v = 0;
    }
    total[i] = sum;
}

struct Buffer {
    void* ptr = nullptr;
    size_t bytes = 0;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    ~Buffer() { if (ptr) cudaFree(ptr); }
    void alloc(size_t n) {
        bytes = n;
        check(cudaMalloc(&ptr, n ? n : 1));
        check(cudaMemset(ptr, 0, n));
    }
    // scratch space: reallocate only to grow
    void alloc_at_least(size_t n) {
        if (n <= bytes) return;
        if (ptr) check(cudaFree(ptr));
        ptr = nullptr, bytes = 0;
        alloc(n);
    }
    void upload(const void* src, size_t n) {
        if (n) check(cudaMemcpy(ptr, src, n, cudaMemcpyDefault));
    }
};

constexpr int THREADS = 256;
int blocks(size_t n) { return int((n + THREADS - 1) / THREADS); }

struct Base {
    virtual ~Base() = default;
    virtual void frame_extrema(int count, const void* centers) = 0;
    virtual void push(int count, const void* p, const void* u, const void* fc, const void* fn, const void* fa,
                      const void* fv, const void* facc) = 0;
    virtual void finish(void* thickness, void* loading, void* maximum_delay) = 0;
    virtual void drain(int end, void* thickness, void* loading) = 0;
};

template <class T> struct Solver : Base {
    F1AConfig cfg;
    Params<T> P{};
    Buffer centers, normals, areas, obs, ref_distance, t, q, dt, cosine, sine;
    Buffer p, u, fc, fn, fa, fv, facc, hist[2], prev, out, flags, range, total;
    std::vector<T> max_delay;
    int next_frame = 0, current_hist = 0, extrema_frames = 0;
    bool delays_ready = false;

    Solver(const F1AConfig& c, const void* centers_, const void* normals_, const void* areas_, const void* times_,
           const void* query_, const void* observers_)
        : cfg(c) {
        const size_t F = c.faces, O = c.observers, N = c.times, B = c.block_capacity;
        if (c.faces <= 0 || c.observers <= 0 || c.times <= 0 || c.block_capacity <= 0)
            throw std::runtime_error("faces, observers, times and block_capacity must be positive.");
        if (F * O > size_t(std::numeric_limits<int>::max()) - THREADS)
            throw std::runtime_error("faces * observers exceeds the supported 2^31.");

        auto fill = [](Buffer& b, const void* src, size_t n) {
            b.alloc(n * sizeof(T));
            b.upload(src, n * sizeof(T));
        };
        fill(centers, centers_, 3 * F);
        fill(normals, normals_, 3 * F);
        fill(areas, areas_, F);
        fill(obs, observers_, 3 * O);
        fill(t, times_, N);
        fill(q, query_, N);

        const T* times = static_cast<const T*>(times_);
        std::vector<T> host_times(N);
        check(cudaMemcpy(host_times.data(), times, N * sizeof(T), cudaMemcpyDefault));
        std::vector<T> step(N), cs(N, T(1)), sn(N, T(0));
        step[0] = host_times[0] > T(0) ? host_times[0] : T(1.0e30);
        for (size_t i = 1; i < N; ++i) step[i] = host_times[i] - host_times[i - 1];

        P.faces = c.faces, P.observers = c.observers, P.times = c.times;
        P.permeable = c.permeable, P.moving = c.moving, P.adjust = c.adjust_time_step;
        P.rigid = c.rigid_rotation, P.has_delay = c.has_response_delay;
        P.rho = T(c.density), P.c = T(c.sound_speed), P.delay = T(c.response_delay);
        P.spacing = T(c.uniform_spacing), P.epsilon = T(c.uniform_epsilon);
        P.omega = {T(c.omega[0]), T(c.omega[1]), T(c.omega[2])};
        P.rot_center = {T(c.rotation_center[0]), T(c.rotation_center[1]), T(c.rotation_center[2])};
        const T norm = std::sqrt(dot(P.omega, P.omega));
        P.spinning = c.rigid_rotation && norm != T(0);
        if (P.spinning) {
            P.axis = P.omega / norm;
            const T pi = T(M_PI), two_pi = T(2.0 * M_PI);
            for (size_t i = 0; i < N; ++i) {
                const T raw = norm * (host_times[i] - T(c.rotation_reference_time));
                T wrapped = std::fmod(raw + pi, two_pi);
                if (wrapped < T(0)) wrapped += two_pi;
                const T angle = wrapped - pi;
                cs[i] = std::cos(angle);
                sn[i] = std::sin(angle);
            }
        }
        fill(dt, step.data(), N);
        fill(cosine, cs.data(), N);
        fill(sine, sn.data(), N);

        p.alloc(B * F * sizeof(T));
        if (c.permeable) u.alloc(B * F * 3 * sizeof(T));
        if (c.moving && !c.rigid_rotation) {
            fc.alloc(B * F * 3 * sizeof(T));
            fn.alloc(B * F * 3 * sizeof(T));
            fa.alloc(B * F * sizeof(T));
            fv.alloc(B * F * 3 * sizeof(T));
            facc.alloc(B * F * 3 * sizeof(T));
        }
        hist[0].alloc(8 * F * sizeof(T));
        hist[1].alloc(8 * F * sizeof(T));
        prev.alloc(3 * F * O * sizeof(T));
        flags.alloc(sizeof(int));
        ref_distance.alloc(O * sizeof(T));

        P.window = c.window > 0 ? std::min(c.window, c.times) : c.times;
        // Up to 64 output replicas within 256 MiB.
        const size_t one = 2 * O * size_t(P.window) * sizeof(T);
        P.replicas = int(std::max<size_t>(1, std::min<size_t>({64, F, (size_t(256) << 20) / one})));
        out.alloc(one * P.replicas);

        P.centers = (const T*)centers.ptr, P.normals = (const T*)normals.ptr, P.areas = (const T*)areas.ptr;
        P.obs = (const T*)obs.ptr, P.ref_distance = (const T*)ref_distance.ptr;
        P.t = (const T*)t.ptr, P.q = (const T*)q.ptr, P.dt = (const T*)dt.ptr;
        P.cosine = (const T*)cosine.ptr, P.sine = (const T*)sine.ptr;
        P.p = (const T*)p.ptr, P.u = (const T*)u.ptr;
        P.fc = (const T*)fc.ptr, P.fn = (const T*)fn.ptr, P.fv = (const T*)fv.ptr, P.facc = (const T*)facc.ptr;
        P.prev = (T*)prev.ptr, P.out = (T*)out.ptr, P.flags = (int*)flags.ptr;

        if (c.moving) {
            std::vector<T> init(2 * F * O);
            for (size_t i = 0; i < F * O; ++i) {
                init[2 * i] = std::numeric_limits<T>::infinity();
                init[2 * i + 1] = T(0);
            }
            fill(range, init.data(), init.size());
        }
    }

    void raise_flags() {
        check(cudaGetLastError());
        int f = 0;
        check(cudaMemcpy(&f, flags.ptr, sizeof f, cudaMemcpyDeviceToHost));
        if (f) throw std::runtime_error(describe(f));
    }

    void check_count(int count) const {
        if (count <= 0 || count > cfg.block_capacity) throw std::runtime_error("Invalid frame block size.");
    }

    void frame_extrema(int count, const void* frame_centers) override {
        check_count(count);
        if (!cfg.moving || cfg.rigid_rotation || delays_ready)
            throw std::runtime_error("frame_extrema applies to per-frame geometry, before the first push.");
        fc.upload(frame_centers, size_t(count) * cfg.faces * 3 * sizeof(T));
        distance_range<T><<<blocks(size_t(cfg.faces) * cfg.observers), THREADS>>>(P, (const T*)fc.ptr, 0, count,
                                                                                 (T*)range.ptr);
        raise_flags();
        extrema_frames += count;
    }

    // Reference (nearest) distance and maximum delay per observer.
    void prepare_delays() {
        if (delays_ready) return;
        const int F = cfg.faces, O = cfg.observers;
        std::vector<T> lo(O, std::numeric_limits<T>::infinity()), hi(O, T(0));
        if (cfg.moving) {
            if (cfg.rigid_rotation) {
                for (int start = 0; start < cfg.times; start += 256) {
                    distance_range<T><<<blocks(size_t(F) * O), THREADS>>>(P, nullptr, start,
                                                                         std::min(256, cfg.times - start), (T*)range.ptr);
                    check(cudaDeviceSynchronize());
                }
                raise_flags();
            } else if (extrema_frames != cfg.times && (cfg.has_response_delay || extrema_frames != 0)) {
                throw std::runtime_error("frame_extrema must cover every frame before the first push.");
            }
            std::vector<T> host(2 * size_t(F) * O);
            check(cudaMemcpy(host.data(), range.ptr, host.size() * sizeof(T), cudaMemcpyDeviceToHost));
            for (int o = 0; o < O; ++o)
                for (int f = 0; f < F; ++f) {
                    const size_t i = size_t(o) * F + f;
                    lo[o] = std::min(lo[o], host[2 * i]);
                    hi[o] = std::max(hi[o], host[2 * i + 1]);
                }
        } else {
            std::vector<T> c(3 * size_t(F)), x(3 * size_t(O));
            check(cudaMemcpy(c.data(), centers.ptr, c.size() * sizeof(T), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(x.data(), obs.ptr, x.size() * sizeof(T), cudaMemcpyDeviceToHost));
            for (int o = 0; o < O; ++o)
                for (int f = 0; f < F; ++f) {
                    const V3<T> d = load3(x.data(), o) - load3(c.data(), f);
                    const T r = std::sqrt(dot(d, d));
                    if (r <= T(0)) throw std::runtime_error("An observer cannot coincide with a face centre.");
                    lo[o] = std::min(lo[o], r);
                    hi[o] = std::max(hi[o], r);
                }
        }
        // per-frame geometry streamed without an extrema pass (physical delay only): maximum unknown
        const bool unknown = cfg.moving && !cfg.rigid_rotation && extrema_frames == 0;
        max_delay.resize(O);
        for (int o = 0; o < O; ++o)
            max_delay[o] = unknown                  ? std::numeric_limits<T>::quiet_NaN()
                           : cfg.has_response_delay ? (hi[o] - lo[o]) / P.c + P.delay
                                                    : hi[o] / P.c;
        ref_distance.upload(lo.data(), O * sizeof(T));
        delays_ready = true;
    }

    template <int MODE, bool PERMEABLE> void launch(int count) {
        march<T, MODE, PERMEABLE><<<blocks(size_t(cfg.faces) * cfg.observers), THREADS>>>(P, next_frame, count);
    }

    void push(int count, const void* p_, const void* u_, const void* fc_, const void* fn_, const void* fa_,
              const void* fv_, const void* facc_) override {
        check_count(count);
        if (next_frame + count > cfg.times) throw std::runtime_error("More frames pushed than source times.");
        prepare_delays();
        const size_t n = size_t(count) * cfg.faces * sizeof(T);
        if (!p_) throw std::runtime_error("pressure is required.");
        p.upload(p_, n);
        if (cfg.permeable) {
            if (!u_) throw std::runtime_error("permeable=True requires fluid velocity in every source frame.");
            u.upload(u_, 3 * n);
        }
        if (cfg.moving && !cfg.rigid_rotation) {
            if (!fc_ || !fn_ || !fv_ || !facc_) throw std::runtime_error("Per-frame geometry is incomplete.");
            fc.upload(fc_, 3 * n);
            fn.upload(fn_, 3 * n);
            fv.upload(fv_, 3 * n);
            facc.upload(facc_, 3 * n);
            if (fa_) fa.upload(fa_, n);
            P.fa = fa_ ? (const T*)fa.ptr : nullptr;
        }
        P.hist_in = (const T*)hist[current_hist].ptr;
        P.hist_out = (T*)hist[1 - current_hist].ptr;
        if (cfg.moving)
            cfg.permeable ? launch<2, true>(count) : launch<2, false>(count);
        else if (cfg.uniform)
            cfg.permeable ? launch<0, true>(count) : launch<0, false>(count);
        else
            cfg.permeable ? launch<1, true>(count) : launch<1, false>(count);
        raise_flags();  // synchronizes, so the caller may reuse its buffers
        current_hist = 1 - current_hist;
        next_frame += count;
    }

    // Bins [first, first + count) to the host.
    void read_bins(int first, int count, bool clear, void* thickness, void* loading) {
        const size_t length = size_t(cfg.observers) * count;
        total.alloc_at_least(2 * length * sizeof(T));
        collect<T><<<blocks(2 * length), THREADS>>>((T*)out.ptr, P.replicas, cfg.observers, P.window, first, count, clear,
                                                   (T*)total.ptr);
        check(cudaGetLastError());
        check(cudaMemcpy(thickness, total.ptr, length * sizeof(T), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(loading, (const T*)total.ptr + length, length * sizeof(T), cudaMemcpyDeviceToHost));
    }

    void finish(void* thickness, void* loading, void* maximum_delay) override {
        if (!delays_ready) throw std::runtime_error("No source frame has been pushed.");
        if (P.window < cfg.times || P.drained) throw std::runtime_error("A windowed solver is read with drain.");
        read_bins(0, cfg.times, false, thickness, loading);
        std::copy(max_delay.begin(), max_delay.end(), static_cast<T*>(maximum_delay));
    }

    void drain(int end, void* thickness, void* loading) override {
        if (end < P.drained || end > next_frame || end - P.drained > P.window)
            throw std::runtime_error("Invalid drain range.");
        if (end == P.drained) return;
        read_bins(P.drained, end - P.drained, true, thickness, loading);
        P.drained = end;
    }
};

template <class Fn> int guarded(Fn&& fn) {
    try {
        fn();
        return 0;
    } catch (const std::exception& e) {
        g_error = e.what();
        return 1;
    }
}

}  // namespace

struct F1AState { Base* impl; };

extern "C" {

F1AState* f1a_create(const F1AConfig* c, const void* centers, const void* normals, const void* areas, const void* times,
                     const void* query_times, const void* observers) {
    F1AState* s = nullptr;
    guarded([&] {
        Base* impl = c->use_float
                         ? static_cast<Base*>(new Solver<float>(*c, centers, normals, areas, times, query_times, observers))
                         : static_cast<Base*>(new Solver<double>(*c, centers, normals, areas, times, query_times, observers));
        s = new F1AState{impl};
    });
    return s;
}

int f1a_frame_extrema(F1AState* s, int count, const void* centers) {
    return guarded([&] { s->impl->frame_extrema(count, centers); });
}

int f1a_push(F1AState* s, int count, const void* p, const void* u, const void* fc, const void* fn, const void* fa,
             const void* fv, const void* facc) {
    return guarded([&] { s->impl->push(count, p, u, fc, fn, fa, fv, facc); });
}

int f1a_drain(F1AState* s, int end, void* thickness, void* loading) {
    return guarded([&] { s->impl->drain(end, thickness, loading); });
}

int f1a_finish(F1AState* s, void* thickness, void* loading, void* maximum_delay) {
    return guarded([&] { s->impl->finish(thickness, loading, maximum_delay); });
}

void f1a_destroy(F1AState* s) {
    if (s) {
        delete s->impl;
        delete s;
    }
}

const char* f1a_last_error(void) { return g_error.c_str(); }
}
