// vec.hpp: constants and 3-vector arithmetic shared by host and device code.
#pragma once
#include <array>
#include <cmath>
#include <vector>

#ifdef __CUDACC__
#define GF_HD __host__ __device__
#else
#define GF_HD
#endif

namespace gf {

constexpr double PI = 3.14159265358979323846;
// OpenFOAM's scalar limits
constexpr double SMALL = 1e-15;
constexpr double VSMALL = 1e-300;
constexpr double ROOTVSMALL = 1e-150;

using V3 = std::array<double, 3>;

GF_HD inline V3 sub(const V3& a, const V3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
GF_HD inline V3 add(const V3& a, const V3& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
GF_HD inline V3 mul(double s, const V3& a) { return {s * a[0], s * a[1], s * a[2]}; }
GF_HD inline double dot(const V3& a, const V3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
GF_HD inline V3 cross(const V3& a, const V3& b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
GF_HD inline double mag(const V3& a) { return std::sqrt(dot(a, a)); }

// p turned about the unit `axis` through `origin` by the angle with cosine c and sine s (Rodrigues).
// vector: p is a direction, so the origin does not enter.
GF_HD inline V3 rotateAbout(const V3& p, const V3& origin, const V3& axis, double c, double s, bool vector)
{
    const V3 r = vector ? p : sub(p, origin);
    const V3 q = add(add(mul(c, r), mul(s, cross(axis, r))), mul((1 - c) * dot(axis, r), axis));
    return vector ? q : add(q, origin);
}

GF_HD inline void put(double* v, long n, long i, const V3& x) { v[i] = x[0]; v[n + i] = x[1]; v[2 * n + i] = x[2]; }
// element i of a 3-component array of n elements stored component by component
GF_HD inline V3 at(const double* v, long n, long i) { return {v[i], v[n + i], v[2 * n + i]}; }
// element i of a 3-component array of n elements stored component by component
inline V3 at(const std::vector<double>& v, int n, int i) { return {v[i], v[n + i], v[2 * n + i]}; }
inline void put(std::vector<double>& v, int n, int i, const V3& x) { v[i] = x[0]; v[n + i] = x[1]; v[2 * n + i] = x[2]; }

} // namespace gf
