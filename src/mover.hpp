// mover.hpp: the geometry of gpufoam's sliding-interface mover, shared by the host (mover.cpp) and device
// (gpumover.cu) versions.
#pragma once
#include "ncc.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#ifdef __CUDACC__
#define GF_HD __host__ __device__
#else
#define GF_HD
#endif

namespace gf {

constexpr double PI = 3.14159265358979323846;
GF_HD inline V3 sub(const V3& a, const V3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
GF_HD inline V3 add(const V3& a, const V3& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
GF_HD inline V3 mul(double s, const V3& a) { return {s * a[0], s * a[1], s * a[2]}; }
GF_HD inline double dot(const V3& a, const V3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
GF_HD inline V3 cross(const V3& a, const V3& b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
GF_HD inline double mag(const V3& a) { return std::sqrt(dot(a, a)); }

struct P2 { double u, v; };
GF_HD inline double orient(const P2& a, const P2& b, const P2& c) { return (b.u - a.u) * (c.v - a.v) - (b.v - a.v) * (c.u - a.u); }

// area and first moments of the intersection of two triangles (a clipped by b)
GF_HD inline void clipTriangles(const P2* a, const P2* b, double sign, double& area, double& mu, double& mv)
{
    P2 poly[8], next[8]; int n = 3;
    for (int i = 0; i < 3; ++i) poly[i] = a[i];
    const double ob = orient(b[0], b[1], b[2]);
    if (ob == 0) return;
    const double s = ob > 0 ? 1.0 : -1.0;
    for (int e = 0; e < 3 && n; ++e) {
        const P2 &p = b[e], &q = b[(e + 1) % 3];
        int m = 0;
        for (int i = 0; i < n; ++i) {
            const P2 &x = poly[i], &y = poly[(i + 1) % n];
            const double dx = s * orient(p, q, x), dy = s * orient(p, q, y);
            if (dx >= 0) next[m++] = x;
            if ((dx >= 0) != (dy >= 0)) { const double t = dx / (dx - dy); next[m++] = {x.u + t * (y.u - x.u), x.v + t * (y.v - x.v)}; }
        }
        n = m;
        for (int i = 0; i < n; ++i) poly[i] = next[i];
    }
    for (int i = 1; i + 1 < n; ++i) {
        const double t = 0.5 * std::fabs(orient(poly[0], poly[i], poly[i + 1])) * sign;
        area += t;
        mu += t * (poly[0].u + poly[i].u + poly[i + 1].u) / 3;
        mv += t * (poly[0].v + poly[i].v + poly[i + 1].v) / 3;
    }
}

struct Face2 {
    int face, cell;           // base face, the cell on this side
    V3 S, Cf;                 // area vector out of that cell, centre (relative to the origin)
    double swept = 0;         // rigid-rotation swept volume per step along S (rotor side)
    int surf;                 // 0 / 1: end disks, 2: cylinder
    int n = 0; P2 p[8];       // polygon: (x, y) on a disk, (theta, z) on the cylinder
    double area = 0;          // signed area in clipping coordinates
};

// stator faces are binned in clipping coordinates
struct BinGrid {
    static constexpr int ND = 256, NT = 180, NZ = 128;
    double R = 0, zLo = 0, zHi = 0;
    GF_HD static int clampi(int v, int n) { return v < 0 ? 0 : v > n - 1 ? n - 1 : v; }
    // bins [i0,i1] x [j0,j1] touched by face f; on the cylinder i runs modulo NT
    GF_HD void range(const Face2& f, int& i0, int& i1, int& j0, int& j1) const
    {
        double lo[2] = {1e300, 1e300}, hi[2] = {-1e300, -1e300};
        for (int k = 0; k < f.n; ++k) {
            const double q[2] = {f.p[k].u, f.p[k].v};
            for (int d = 0; d < 2; ++d) { lo[d] = q[d] < lo[d] ? q[d] : lo[d]; hi[d] = q[d] > hi[d] ? q[d] : hi[d]; }
        }
        if (f.surf == 2) {
            i0 = int(std::floor(lo[0] / (2 * PI) * NT)); i1 = int(std::floor(hi[0] / (2 * PI) * NT));
            if (i1 - i0 >= NT) i1 = i0 + NT - 1;
            j0 = clampi(int((lo[1] - zLo) / (zHi - zLo) * NZ), NZ); j1 = clampi(int((hi[1] - zLo) / (zHi - zLo) * NZ), NZ);
        } else {
            auto x = [&](double v) { return clampi(int((v + 1.01 * R) / (2.02 * R) * ND), ND); };
            i0 = x(lo[0]); i1 = x(hi[0]); j0 = x(lo[1]); j1 = x(hi[1]);
        }
    }
};

struct Mover : BinGrid {
    std::vector<Face2> stator, rotor;
    double omegaSign = 1;
    std::vector<int> bins[3];                  // stator faces per bin (CSR per surface)
    std::vector<int> start[3];
};

// the rotor face turned through `turn` radians in clipping coordinates
GF_HD inline Face2 turnFace(Face2 F, double turn, double c, double s)
{
    if (F.surf == 2) for (int k = 0; k < F.n; ++k) F.p[k].u += turn;
    else for (int k = 0; k < F.n; ++k) F.p[k] = {c * F.p[k].u - s * F.p[k].v, s * F.p[k].u + c * F.p[k].v};
    return F;
}

// F's polygon moved next to G (written to a); false if their bounding boxes do not overlap
GF_HD inline bool boxesOverlap(P2 (&a)[8], const Face2& F, const Face2& G)
{
    // on the cylinder bring the rotor face to the same turn of theta as the stator face
    const double shift = F.surf == 2 ? 2 * PI * std::round((G.p[0].u - F.p[0].u) / (2 * PI)) : 0.0;
    for (int k = 0; k < F.n; ++k) a[k] = {F.p[k].u + shift, F.p[k].v};
    double lo[2] = {1e300, 1e300}, hi[2] = {-1e300, -1e300}, glo[2] = {1e300, 1e300}, ghi[2] = {-1e300, -1e300};
    for (int k = 0; k < F.n; ++k) {
        lo[0] = a[k].u < lo[0] ? a[k].u : lo[0]; hi[0] = a[k].u > hi[0] ? a[k].u : hi[0];
        lo[1] = a[k].v < lo[1] ? a[k].v : lo[1]; hi[1] = a[k].v > hi[1] ? a[k].v : hi[1];
    }
    for (int k = 0; k < G.n; ++k) {
        glo[0] = G.p[k].u < glo[0] ? G.p[k].u : glo[0]; ghi[0] = G.p[k].u > ghi[0] ? G.p[k].u : ghi[0];
        glo[1] = G.p[k].v < glo[1] ? G.p[k].v : glo[1]; ghi[1] = G.p[k].v > ghi[1] ? G.p[k].v : ghi[1];
    }
    return !(lo[0] >= ghi[0] || hi[0] <= glo[0] || lo[1] >= ghi[1] || hi[1] <= glo[1]);
}

// Overlap of the turned rotor face F with stator face G; turnedS is F's area vector at this position.
// S: area vector of the shared piece out of the rotor, centre: relative to the origin, flux: its swept volume.
// a is scratch for F's polygon.
GF_HD inline bool overlapFaces(P2 (&a)[8], const Face2& F, const Face2& G, const V3& turnedS, V3& S, V3& centre, double& flux)
{
    if (!boxesOverlap(a, F, G)) return false;
    // fan triangles with their orientation signs: exact for any simple polygon
    double area = 0, mu = 0, mv = 0;
    for (int i = 1; i + 1 < F.n; ++i) {
        const P2 ta[3] = {a[0], a[i], a[i + 1]};
        const double sa = orient(ta[0], ta[1], ta[2]) * F.area >= 0 ? 1.0 : -1.0;
        for (int j = 1; j + 1 < G.n; ++j) {
            const P2 tb[3] = {G.p[0], G.p[j], G.p[j + 1]};
            const double sb = orient(tb[0], tb[1], tb[2]) * G.area >= 0 ? 1.0 : -1.0;
            clipTriangles(ta, tb, sa * sb, area, mu, mv);
        }
    }
    const double fa = std::fabs(F.area), ga = std::fabs(G.area);
    if (!(area > 1e-9 * (fa < ga ? fa : ga))) return false;
    const double cu = mu / area, cv = mv / area;
    // area vector out of the rotor: the overlapped share of both faces' own area vectors, so that faces
    // which coincide leave nothing over
    S = sub(mul(0.5 * area / fa, turnedS), mul(0.5 * area / ga, G.S));
    if (F.surf == 2) {
        const double rad = std::hypot(G.Cf[0], G.Cf[1]);
        centre = {rad * std::cos(cu), rad * std::sin(cu), cv};
    } else centre = {cu, cv, G.Cf[2]};
    flux = F.swept * area / fa;
    return true;
}

} // namespace gf
