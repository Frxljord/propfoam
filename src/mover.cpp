// mover.cpp: gpufoam's own sliding-interface mover (replaces the OpenFOAM-13 export).
// The zone boundary must be a surface of revolution about z made of a cylinder and flat end disks. Only the
// interface faces are processed: for each rotor position the rotor-side faces are turned and clipped against
// the stator-side faces in the plane of the disk, or in (R*theta, z) on the cylinder.
//   coupled face   one per overlapping pair; area from the overlap
//   wall face      one per interface face and side: its area vector minus those of its coupled pieces, so
//                  every cell stays exactly closed
//   mesh flux      the rigid-rotation swept volume of the rotor face, shared out by overlap; the wall faces take
//                  the remainder, so every cell keeps its volume exactly (geometric conservation law)
// All other faces are a rigid rotation or stationary, so no face outside the interface is corrected.
#include "ncc.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace gf {

namespace {
const double PI = std::acos(-1.0);
inline V3 sub(const V3& a, const V3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
inline V3 add(const V3& a, const V3& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
inline V3 mul(double s, const V3& a) { return {s * a[0], s * a[1], s * a[2]}; }
inline double dot(const V3& a, const V3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline V3 cross(const V3& a, const V3& b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
inline double mag(const V3& a) { return std::sqrt(dot(a, a)); }
inline V3 at(const std::vector<double>& v, int n, int i) { return {v[i], v[n + i], v[2 * n + i]}; }

struct P2 { double u, v; };
inline double orient(const P2& a, const P2& b, const P2& c) { return (b.u - a.u) * (c.v - a.v) - (b.v - a.v) * (c.u - a.u); }

// area and first moments of the intersection of two triangles (a clipped by b)
void clipTriangles(const P2* a, const P2* b, double sign, double& area, double& mu, double& mv)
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
} // namespace

struct Mover {
    std::vector<Face2> stator, rotor;
    double R = 0, zLo = 0, zHi = 0, omegaSign = 1;
    static constexpr int ND = 256, NT = 180, NZ = 128;
    std::vector<int> bins[3];                  // stator faces per bin (CSR per surface)
    std::vector<int> start[3];

    void range(const Face2& f, double dTheta, int& i0, int& i1, int& j0, int& j1) const
    {
        double lo[2] = {1e300, 1e300}, hi[2] = {-1e300, -1e300};
        for (int k = 0; k < f.n; ++k) {
            const double q[2] = {f.p[k].u + (f.surf == 2 ? dTheta : 0), f.p[k].v};
            for (int d = 0; d < 2; ++d) { lo[d] = std::min(lo[d], q[d]); hi[d] = std::max(hi[d], q[d]); }
        }
        if (f.surf == 2) {
            i0 = int(std::floor(lo[0] / (2 * PI) * NT)); i1 = int(std::floor(hi[0] / (2 * PI) * NT));
            if (i1 - i0 >= NT) i1 = i0 + NT - 1;
            auto z = [&](double v) { return std::clamp(int((v - zLo) / (zHi - zLo) * NZ), 0, NZ - 1); };
            j0 = z(lo[1]); j1 = z(hi[1]);
        } else {
            auto x = [&](double v) { return std::clamp(int((v + 1.01 * R) / (2.02 * R) * ND), 0, ND - 1); };
            i0 = x(lo[0]); i1 = x(hi[0]); j0 = x(lo[1]); j1 = x(hi[1]);
        }
    }
};

void SlidingMesh::initMover(double degPerStep)
{
    const double n = 360.0 / degPerStep;
    if (!(degPerStep > 0) || std::fabs(n - std::llround(n)) > 1e-9) throw std::runtime_error("deg/step must divide 360 degrees");
    nPos_ = int(std::llround(n)); degPerStep_ = degPerStep;
    symmetric_ = nPos_ % 2 == 0 && !std::getenv("GF_NO_SYMMETRY") && findSymmetry();
    nStored_ = symmetric_ ? nPos_ / 2 : nPos_;
    if (std::fabs(std::fabs(axis_[2]) - 1) > 1e-12) throw std::runtime_error("mover: the rotation axis must be z");
    const Mesh& b = base_;
    auto m = std::make_shared<Mover>();
    m->omegaSign = axis_[2] > 0 ? 1 : -1;
    auto point = [&](int p) { return sub({b.points[3 * p], b.points[3 * p + 1], b.points[3 * p + 2]}, origin_); };
    m->zLo = 1e300; m->zHi = -1e300;
    for (int f : iface_) for (int j = b.faceOffsets[f]; j < b.faceOffsets[f + 1]; ++j) {
        const V3 x = point(b.faceLabels[j]);
        m->R = std::max(m->R, std::hypot(x[0], x[1])); m->zLo = std::min(m->zLo, x[2]); m->zHi = std::max(m->zHi, x[2]);
    }
    const double tol = 1e-6 * m->R;

    // volume swept by a face turning through one step (positive along its area vector): divergence theorem over
    // the solid between the two positions; the side surfaces are averaged over both diagonals, so that
    // neighbouring faces cancel exactly and a closed cell sweeps zero net volume
    const double dTheta = degPerStep * PI / 180;
    auto swept = [&](int f) {
        const int s = b.faceOffsets[f], np = b.faceOffsets[f + 1] - s;
        V3 now[8], old[8], cn{0, 0, 0}, co{0, 0, 0};
        if (np > 8) throw std::runtime_error("mover: face with more than 8 points");
        for (int k = 0; k < np; ++k) {
            const int p = b.faceLabels[s + k];
            const V3 x{b.points[3 * p], b.points[3 * p + 1], b.points[3 * p + 2]};
            now[k] = sub(x, origin_); old[k] = sub(rotate(x, -dTheta, false), origin_);
            cn = add(cn, mul(1.0 / np, now[k])); co = add(co, mul(1.0 / np, old[k]));
        }
        auto tet = [](const V3& a, const V3& b_, const V3& c) { return dot(a, cross(b_, c)) / 6; };
        double v = 0;
        for (int k = 0; k < np; ++k) {
            const int l = (k + 1) % np;
            v += tet(cn, now[k], now[l]) - tet(co, old[k], old[l]);
            // side quad old[k] -> old[l] -> now[l] -> now[k]
            v += 0.5 * (tet(old[k], old[l], now[l]) + tet(old[k], now[l], now[k]) + tet(old[k], old[l], now[k]) + tet(old[l], now[l], now[k]));
        }
        return v;
    };
    sweptInternal_.assign(regular_.size(), 0.0); sweptBoundary_.assign(b.nBFaces(), 0.0);
#pragma omp parallel for schedule(static)
    for (long i = 0; i < long(regular_.size()); ++i) if (faceRot_[regular_[i]]) sweptInternal_[i] = swept(regular_[i]);
    for (int j = 0; j < b.nBFaces(); ++j) if (faceRot_[b.nInternalFaces + j]) sweptBoundary_[j] = swept(b.nInternalFaces + j);

    for (int f : iface_) {
        const bool ownRot = b.zoneCell[b.owner[f]];
        const int s = b.faceOffsets[f], np = b.faceOffsets[f + 1] - s;
        if (np > 8) throw std::runtime_error("mover: face with more than 8 points");
        bool onLo = true, onHi = true, onSide = true;
        V3 x[8];
        for (int k = 0; k < np; ++k) {
            x[k] = point(b.faceLabels[s + k]);
            onLo &= std::fabs(x[k][2] - m->zLo) < tol; onHi &= std::fabs(x[k][2] - m->zHi) < tol;
            onSide &= std::fabs(std::hypot(x[k][0], x[k][1]) - m->R) < tol;
        }
        if (!onLo && !onHi && !onSide)
            throw std::runtime_error("mover: the rotating zone boundary is not a cylinder with flat ends (a face lies off that surface)");
        Face2 F;
        F.face = f; F.n = np; F.surf = onLo ? 0 : onHi ? 1 : 2;
        const double theta0 = std::atan2(x[0][1], x[0][0]);
        for (int k = 0; k < np; ++k) {
            if (F.surf == 2) {
                double t = std::atan2(x[k][1], x[k][0]);
                t -= 2 * PI * std::round((t - theta0) / (2 * PI));
                F.p[k] = {t, x[k][2]};
            } else F.p[k] = {x[k][0], x[k][1]};
        }
        for (int k = 1; k + 1 < np; ++k) F.area += 0.5 * orient(F.p[0], F.p[k], F.p[k + 1]);
        F.Cf = sub(at(b.Cf, b.nFaces, f), origin_);
        const V3 S = at(b.Sf, b.nFaces, f);          // out of the owner
        Face2 st = F, ro = F;
        st.cell = ownRot ? b.neighbour[f] : b.owner[f]; st.S = ownRot ? mul(-1, S) : S;
        ro.cell = ownRot ? b.owner[f] : b.neighbour[f]; ro.S = ownRot ? S : mul(-1, S);
        ro.swept = (ownRot ? 1 : -1) * swept(f);
        m->stator.push_back(st); m->rotor.push_back(ro);
    }

    for (int surf = 0; surf < 3; ++surf) {
        const int ni = surf == 2 ? Mover::NT : Mover::ND, nj = surf == 2 ? Mover::NZ : Mover::ND;
        std::vector<std::vector<int>> cell(size_t(ni) * nj);
        for (int q = 0; q < int(m->stator.size()); ++q) {
            const Face2& F = m->stator[q];
            if (F.surf != surf) continue;
            int i0, i1, j0, j1; m->range(F, 0, i0, i1, j0, j1);
            for (int i = i0; i <= i1; ++i) for (int j = j0; j <= j1; ++j)
                cell[size_t((i % ni + ni) % ni) * nj + j].push_back(q);
        }
        m->start[surf].assign(cell.size() + 1, 0);
        for (size_t c = 0; c < cell.size(); ++c) {
            m->start[surf][c + 1] = m->start[surf][c] + int(cell[c].size());
            m->bins[surf].insert(m->bins[surf].end(), cell[c].begin(), cell[c].end());
        }
    }
    mover_ = m;
    std::printf("mover: %d positions of %g deg (%d computed%s), %zu interface faces per side, cylinder R %.6g, z %.6g to %.6g\n",
                nPos_, degPerStep, nStored_, symmetric_ ? ", 180-degree symmetric" : "", iface_.size(), m->R, m->zLo, m->zHi);
}

NccPosition SlidingMesh::computePosition(int file) const
{
    const Mover& m = *mover_;
    const Mesh& b = base_;
    const int nC = b.nCells, nSide = int(m.stator.size());
    const double angle = angleOfFile(file), turn = m.omegaSign * angle;
    auto cellCentre = [&](int c) {
        V3 x = at(b.C, nC, c);
        if (b.zoneCell[c]) x = rotate(x, angle, false);
        return sub(x, origin_);
    };

    struct Couple { int own, nei; FaceGeo g; };
    std::vector<Couple> coupled; coupled.reserve(6 * size_t(nSide));
    std::vector<V3> sumS(nSide, {0, 0, 0}), sumR(nSide, {0, 0, 0});     // area of the coupled pieces, out of the rotor
    std::vector<double> sweptS(nSide, 0.0), sweptR(nSide, 0.0);
    std::vector<int> seen(nSide, -1), cand;

    for (int r = 0; r < nSide; ++r) {
        Face2 F = m.rotor[r];
        if (F.surf == 2) for (int k = 0; k < F.n; ++k) F.p[k].u += turn;
        else {
            const double c = std::cos(turn), s = std::sin(turn);
            for (int k = 0; k < F.n; ++k) F.p[k] = {c * F.p[k].u - s * F.p[k].v, s * F.p[k].u + c * F.p[k].v};
        }
        const int ni = F.surf == 2 ? Mover::NT : Mover::ND, nj = F.surf == 2 ? Mover::NZ : Mover::ND;
        int i0, i1, j0, j1; m.range(F, 0, i0, i1, j0, j1);
        cand.clear();
        for (int i = i0; i <= i1; ++i) for (int j = j0; j <= j1; ++j) {
            const size_t c = size_t((i % ni + ni) % ni) * nj + j;
            for (int q = m.start[F.surf][c]; q < m.start[F.surf][c + 1]; ++q) {
                const int s = m.bins[F.surf][q];
                if (seen[s] != r) { seen[s] = r; cand.push_back(s); }
            }
        }
        std::sort(cand.begin(), cand.end());
        const V3 turned = rotate(m.rotor[r].S, angle, true);
        for (int s : cand) {
            const Face2& G = m.stator[s];
            // on the cylinder bring the rotor face to the same turn of theta as the stator face
            const double shift = F.surf == 2 ? 2 * PI * std::round((G.p[0].u - F.p[0].u) / (2 * PI)) : 0.0;
            P2 a[8];
            for (int k = 0; k < F.n; ++k) a[k] = {F.p[k].u + shift, F.p[k].v};
            double lo[2] = {1e300, 1e300}, hi[2] = {-1e300, -1e300}, glo[2] = {1e300, 1e300}, ghi[2] = {-1e300, -1e300};
            for (int k = 0; k < F.n; ++k) { lo[0] = std::min(lo[0], a[k].u); hi[0] = std::max(hi[0], a[k].u); lo[1] = std::min(lo[1], a[k].v); hi[1] = std::max(hi[1], a[k].v); }
            for (int k = 0; k < G.n; ++k) { glo[0] = std::min(glo[0], G.p[k].u); ghi[0] = std::max(ghi[0], G.p[k].u); glo[1] = std::min(glo[1], G.p[k].v); ghi[1] = std::max(ghi[1], G.p[k].v); }
            if (lo[0] >= ghi[0] || hi[0] <= glo[0] || lo[1] >= ghi[1] || hi[1] <= glo[1]) continue;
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
            if (!(area > 1e-9 * std::min(fa, ga))) continue;
            const double cu = mu / area, cv = mv / area;
            // area vector out of the rotor: the overlapped share of both faces' own area vectors, so that faces
            // which coincide leave nothing over
            const V3 S = sub(mul(0.5 * area / fa, turned), mul(0.5 * area / ga, G.S));
            const V3 normal = mul(1.0 / mag(S), S);
            V3 centre;
            if (F.surf == 2) {
                const double rad = std::hypot(G.Cf[0], G.Cf[1]);
                centre = {rad * std::cos(cu), rad * std::sin(cu), cv};
            } else centre = {cu, cv, G.Cf[2]};
            const double flux = F.swept * area / fa;
            sumR[r] = add(sumR[r], S); sumS[s] = add(sumS[s], S);
            sweptR[r] += flux; sweptS[s] += flux;

            const int own = std::min(F.cell, G.cell), nei = std::max(F.cell, G.cell);
            const double dir = own == F.cell ? 1.0 : -1.0;
            const V3 Po = cellCentre(own), Pn = cellCentre(nei), d = sub(Pn, Po), nf = mul(dir, normal);
            const double down = std::fabs(dot(nf, sub(centre, Po))), up = std::fabs(dot(nf, sub(Pn, centre)));
            const double ndc = 1.0 / std::max(dot(nf, d), 0.05 * mag(d));
            const V3 k = sub(nf, mul(ndc, d)), Sf = mul(dir, S), Cf = add(centre, origin_);
            coupled.push_back({own, nei, FaceGeo{{Sf[0], Sf[1], Sf[2]}, {Cf[0], Cf[1], Cf[2]}, dir * flux,
                                                 up / (down + up + 1e-300), 1.0 / mag(d), ndc, {k[0], k[1], k[2]}}});
        }
    }

    NccPosition p;
    p.bCell.reserve(2 * size_t(nSide)); p.bGeo.reserve(2 * size_t(nSide));
    auto wall = [&](int cell, V3 S, const V3& orig, V3 rel, double flux) {
        if (!(mag(S) > 1e-12 * mag(orig))) S = mul(1e-12, orig);       // a face needs a direction
        const V3 nf = mul(1.0 / mag(S), S), d = sub(rel, cellCentre(cell)), Cf = add(rel, origin_);
        const double dn = std::max(std::fabs(dot(nf, d)), 0.05 * mag(d));
        p.bCell.push_back(cell);
        p.bGeo.push_back(FaceGeo{{S[0], S[1], S[2]}, {Cf[0], Cf[1], Cf[2]}, flux, 1.0, 1.0 / dn, 1.0 / dn, {0, 0, 0}});
    };
    // nccWall1: stationary side, nccWall2: rotating side
    for (int s = 0; s < nSide; ++s) {
        const Face2& G = m.stator[s];
        wall(G.cell, add(G.S, sumS[s]), G.S, G.Cf, sweptS[s]);
    }
    for (int r = 0; r < nSide; ++r) {
        const Face2& F = m.rotor[r];
        const V3 S = rotate(F.S, angle, true), rel = sub(rotate(add(F.Cf, origin_), angle, false), origin_);
        wall(F.cell, sub(S, sumR[r]), S, rel, F.swept - sweptR[r]);
    }
    p.bGroups = {{"nccWall1", nSide}, {"nccWall2", nSide}};

    // coupled faces in upper-triangular order (owner, neighbour), slotted between the regular faces
    const int nCp = int(coupled.size());
    auto key = [](int o, int n) { return (uint64_t(uint32_t(o)) << 32) | uint32_t(n); };
    std::vector<std::pair<uint64_t, int>> order(nCp);
    for (int i = 0; i < nCp; ++i) order[i] = {key(coupled[i].own, coupled[i].nei), i};
    std::sort(order.begin(), order.end());
    for (int i = 0; i < nCp; ++i) {
        const int before = int(std::upper_bound(regular_.begin(), regular_.end(), order[i].first,
                               [&](uint64_t v, int f) { return v < key(b.owner[f], b.neighbour[f]); }) - regular_.begin());
        const Couple& c = coupled[order[i].second];
        p.cSlot.push_back(before + i); p.cOwn.push_back(c.own); p.cNei.push_back(c.nei); p.cGeo.push_back(c.g);
    }
    return p;
}

} // namespace gf
