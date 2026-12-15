// periodic.cpp: 180-degree rotational periodicity of a half domain (see Periodic in mesh.hpp).
//
// The patch pair comes from system/createNonConformalCouplesDict, as OpenFOAM's createNonConformalCouples takes
// it. Patches that match face for face under the rotation are coupled directly, whatever their shape. Otherwise both
// lie in one plane through the rotation axis, and faces of the second patch are turned by 180 degrees and clipped
// against those of the first in that plane:
//   coupled face   one internal face per overlapping pair, in the frame of its owner cell
//   leftover       any unmatched area of a patch face becomes a slip face (patch nccWallPeriodic), so that
//                  every cell stays closed; there is none where the two patches cover each other
#include "mover.hpp"   // vector helpers, P2, orient, clipTriangles

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <stdexcept>

namespace gf {

namespace {

struct Spec { bool found = false; std::string a, b; V3 axis{0, 0, 0}, centre{0, 0, 0}; };

Spec readSpec(const std::string& caseDir)
{
    Spec s;
    const std::string path = caseDir + "/system/createNonConformalCouplesDict";
    if (!std::filesystem::exists(path)) return s;
    const Dict d = parseDictFile(path);
    const Entry* couples = d.find("nonConformalCouples");
    const Dict& list = couples && couples->isDict() ? *couples->dict : d;
    for (const auto& [name, e] : list.entries) {
        if (!e.isDict() || e.dict->wordOr("transform", "none") != "rotational") continue;
        const Dict& c = *e.dict;
        if (s.found) throw std::runtime_error("periodic: only one rotational patch pair is supported");
        std::vector<std::string> patches;
        for (const Token& t : c.at("patches").tokens) if (t.kind == Token::WORD || t.kind == Token::STRING) patches.push_back(t.s);
        if (patches.size() != 2) throw std::runtime_error("periodic: " + name + " must name two patches");
        s.found = true; s.a = patches[0]; s.b = patches[1];
        s.axis = c.vec("rotationAxis");
        if (c.find("rotationCentre")) s.centre = c.vec("rotationCentre");
        if (std::fabs(std::fabs(c.scalar("rotationAngle")) - 180) > 1e-9)
            throw std::runtime_error("periodic: only rotationAngle 180 (half domain) is supported");
    }
    return s;
}
} // namespace

void Mesh::couplePeriodic(const std::string& caseDir)
{
    periodic = Periodic{};
    const Spec spec = readSpec(caseDir);
    if (!spec.found) return;

    int axis = -1;
    for (int d = 0; d < 3; ++d) if (std::fabs(spec.axis[d]) > 0 && std::fabs(spec.axis[(d + 1) % 3]) == 0 && std::fabs(spec.axis[(d + 2) % 3]) == 0) axis = d;
    if (axis < 0) throw std::runtime_error("periodic: rotationAxis must be a coordinate axis");
    Periodic per;
    for (int d = 0; d < 3; ++d) { per.sign[d] = d == axis ? 1.0 : -1.0; per.offset[d] = d == axis ? 0.0 : 2 * spec.centre[d]; }

    const int ia = patchID(spec.a), ib = patchID(spec.b);
    if (ia < 0 || ib < 0 || ia == ib) throw std::runtime_error("periodic: patches " + spec.a + " / " + spec.b + " not found in the mesh");
    const Patch pa = patches[ia], pb = patches[ib];
    if (pa.kind == PatchKind::Wall || pb.kind == PatchKind::Wall) throw std::runtime_error("periodic: a periodic patch cannot be a wall");

    const int nF = nFaces, nC = nCells, nIold = nInternalFaces;
    auto FC = [&](int f) { return at(Cf, nF, f); };
    auto FA = [&](int f) { return at(Sf, nF, f); };
    auto CC = [&](int c) { return at(C, nC, c); };
    auto point = [&](int p) { return V3{points[3 * p], points[3 * p + 1], points[3 * p + 2]}; };

    // Faces that are images of each other one to one (a half cut out of a rotationally symmetric mesh) are coupled
    // directly; their surface may be warped. Otherwise the patches are clipped against each other in their plane.
    std::vector<int> image(pb.size, -1);   // face of the first patch that the turned face of the second one is
    bool matched = pa.size == pb.size;
    if (matched) {
        std::vector<std::pair<double, int>> byU;
        for (int i = 0; i < pa.size; ++i) byU.push_back({Cf[pa.start + i], i});
        std::sort(byU.begin(), byU.end());
        std::vector<char> taken(pa.size, 0);
        for (int j = 0; j < pb.size && matched; ++j) {
            const int fb = pb.start + j;
            const V3 x = per.rotate(FC(fb));
            const double tol = 1e-4 * std::sqrt(magSf[fb]);
            for (auto it = std::lower_bound(byU.begin(), byU.end(), std::make_pair(x[0] - tol, -1)); it != byU.end() && it->first <= x[0] + tol; ++it) {
                const int i = it->second, fa = pa.start + i;
                if (!taken[i] && mag(sub(FC(fa), x)) <= tol && std::fabs(magSf[fa] - magSf[fb]) <= 1e-6 * magSf[fb]) { image[j] = i; taken[i] = 1; break; }
            }
            matched = image[j] >= 0;
        }
    }

    // the plane: n out of the domain through the first patch, (u, v) coordinates in it
    V3 n{0, 0, 0};
    for (int i = 0; i < pa.size; ++i) n = add(n, FA(pa.start + i));
    n[axis] = 0;
    if (matched && !(mag(n) > 0)) n[(axis + 1) % 3] = 1;   // unused
    if (!(mag(n) > 0)) throw std::runtime_error("periodic: the patches must lie in a plane through the rotation axis");
    n = mul(1.0 / mag(n), n);
    V3 u{0, 0, 0}; u[axis] = 1;
    const V3 v = cross(n, u);
    if (!matched) for (const Patch* p : {&pa, &pb}) for (int i = 0; i < p->size; ++i) {
        const int f = p->start + i;
        const double tol = 1e-3 * std::sqrt(magSf[f]);
        for (int j = faceOffsets[f]; j < faceOffsets[f + 1]; ++j)
            if (std::fabs(dot(n, sub(point(faceLabels[j]), spec.centre))) > tol)
                throw std::runtime_error("periodic: patch " + p->name + " is not in the plane through the rotation axis");
    }

    // face polygons in plane coordinates (second patch: turned by 180 degrees)
    struct Poly { std::vector<P2> p; double area = 0, lo[2], hi[2]; };
    auto polygon = [&](int f, bool turn) {
        Poly q;
        for (int j = faceOffsets[f]; j < faceOffsets[f + 1]; ++j) {
            V3 x = point(faceLabels[j]);
            if (turn) x = per.rotate(x);
            const V3 r = sub(x, spec.centre);
            q.p.push_back({dot(r, u), dot(r, v)});
        }
        for (size_t k = 1; k + 1 < q.p.size(); ++k) q.area += 0.5 * orient(q.p[0], q.p[k], q.p[k + 1]);
        for (int d = 0; d < 2; ++d) { q.lo[d] = 1e300; q.hi[d] = -1e300; }
        for (const P2& x : q.p) {
            q.lo[0] = std::min(q.lo[0], x.u); q.hi[0] = std::max(q.hi[0], x.u);
            q.lo[1] = std::min(q.lo[1], x.v); q.hi[1] = std::max(q.hi[1], x.v);
        }
        return q;
    };
    std::vector<Poly> A(pa.size);
    double lo[2] = {1e300, 1e300}, hi[2] = {-1e300, -1e300};
    for (int i = 0; i < pa.size && !matched; ++i) {
        A[i] = polygon(pa.start + i, false);
        for (int d = 0; d < 2; ++d) { lo[d] = std::min(lo[d], A[i].lo[d]); hi[d] = std::max(hi[d], A[i].hi[d]); }
    }
    const int nBin = std::max(1, std::min(1024, int(std::sqrt(double(pa.size)))));
    auto bin = [&](double x, int d) { return std::clamp(int((x - lo[d]) / (hi[d] - lo[d]) * nBin), 0, nBin - 1); };
    std::vector<std::vector<int>> grid(size_t(nBin) * nBin);
    for (int i = 0; i < pa.size && !matched; ++i)
        for (int k = bin(A[i].lo[0], 0); k <= bin(A[i].hi[0], 0); ++k)
            for (int l = bin(A[i].lo[1], 1); l <= bin(A[i].hi[1], 1); ++l) grid[size_t(k) * nBin + l].push_back(i);

    struct Couple { int own, nei, a, b; bool aOwner; double area; V3 S, Cf; int labels; };
    std::vector<Couple> couples;
    std::vector<V3> leftA(pa.size), leftB(pb.size);
    for (int i = 0; i < pa.size; ++i) leftA[i] = FA(pa.start + i);
    for (int j = 0; j < pb.size; ++j) leftB[j] = FA(pb.start + j);
    std::vector<int> seen(pa.size, -1), cand;
    // one coupled face, from S (out of the first patch's cell) and centre x
    auto couple = [&](int i, int j, double area, V3 S, V3 x) {
        const int fa = pa.start + i, fb = pb.start + j;
        leftA[i] = sub(leftA[i], S);
        leftB[j] = add(leftB[j], mul(1.0, V3{per.sign[0] * S[0], per.sign[1] * S[1], per.sign[2] * S[2]}));
        const int ca = owner[fa], cb = owner[fb];
        if (ca == cb) throw std::runtime_error("periodic: a cell is its own periodic neighbour (cells must not straddle the axis)");
        Couple c{std::min(ca, cb), std::max(ca, cb), i, j, ca < cb, area, S, x, fa};
        if (!c.aOwner) {   // seen from the cell on the second patch: turn, and point out of it
            c.S = {-per.sign[0] * S[0], -per.sign[1] * S[1], -per.sign[2] * S[2]};
            c.Cf = per.rotate(x); c.labels = fb;
        }
        couples.push_back(c);
    };
    for (int j = 0; j < pb.size && matched; ++j) { const int fa = pa.start + image[j]; couple(image[j], j, magSf[fa], FA(fa), FC(fa)); }
    for (int j = 0; j < pb.size && !matched; ++j) {
        const int fb = pb.start + j;
        const Poly B = polygon(fb, true);
        cand.clear();
        for (int k = bin(B.lo[0], 0); k <= bin(B.hi[0], 0); ++k)
            for (int l = bin(B.lo[1], 1); l <= bin(B.hi[1], 1); ++l)
                for (int i : grid[size_t(k) * nBin + l]) if (seen[i] != j) { seen[i] = j; cand.push_back(i); }
        std::sort(cand.begin(), cand.end());
        for (int i : cand) {
            const Poly& G = A[i];
            if (B.lo[0] >= G.hi[0] || B.hi[0] <= G.lo[0] || B.lo[1] >= G.hi[1] || B.hi[1] <= G.lo[1]) continue;
            // fan triangles with their orientation signs: exact for any simple polygon
            double area = 0, mu = 0, mv = 0;
            for (size_t s = 1; s + 1 < B.p.size(); ++s) {
                const P2 tb[3] = {B.p[0], B.p[s], B.p[s + 1]};
                const double sb = orient(tb[0], tb[1], tb[2]) * B.area >= 0 ? 1.0 : -1.0;
                for (size_t t = 1; t + 1 < G.p.size(); ++t) {
                    const P2 ta[3] = {G.p[0], G.p[t], G.p[t + 1]};
                    const double sa = orient(ta[0], ta[1], ta[2]) * G.area >= 0 ? 1.0 : -1.0;
                    clipTriangles(tb, ta, sa * sb, area, mu, mv);
                }
            }
            const int fa = pa.start + i;
            if (!(area > 1e-8 * std::min(magSf[fa], magSf[fb]))) continue;
            // geometry in the frame of the first patch; coinciding faces keep their own
            V3 S, x;
            if (std::fabs(area - magSf[fa]) < 1e-8 * magSf[fa] && std::fabs(area - magSf[fb]) < 1e-8 * magSf[fb]) { S = FA(fa); x = FC(fa); }
            else {
                S = mul(area / magSf[fa], FA(fa));
                x = add(spec.centre, add(mul(mu / area, u), mul(mv / area, v)));
            }
            couple(i, j, area, S, x);
        }
    }
    if (couples.empty()) throw std::runtime_error("periodic: the two patches do not overlap under the rotation");

    // unmatched area
    struct Left { int cell, face; V3 S; };
    std::vector<Left> left;
    double total = 0, open = 0;
    auto leftovers = [&](const Patch& p, const std::vector<V3>& rest) {
        for (int i = 0; i < p.size; ++i) {
            const int f = p.start + i;
            total += magSf[f];
            if (mag(rest[i]) > 1e-7 * magSf[f]) { open += mag(rest[i]); left.push_back({owner[f], f, rest[i]}); }
        }
    };
    leftovers(pa, leftA); leftovers(pb, leftB);
    per.uncovered = open / total;
    if (per.uncovered > 0.05) throw std::runtime_error("periodic: more than 5% of " + spec.a + " / " + spec.b + " is unmatched");

    // new face list: internal faces (old and coupled, upper-triangular order), other boundary faces, leftovers
    std::sort(couples.begin(), couples.end(), [](const Couple& x, const Couple& y) {
        if (x.own != y.own) return x.own < y.own;
        if (x.nei != y.nei) return x.nei < y.nei;
        return x.a != y.a ? x.a < y.a : x.b < y.b; });
    struct NewFace { int old, couple, left; };
    std::vector<NewFace> list;
    list.reserve(size_t(nF) + couples.size());
    size_t next = 0;
    auto before = [&](const Couple& c, int f) { return c.own != owner[f] ? c.own < owner[f] : c.nei < neighbour[f]; };
    for (int f = 0; f < nIold; ++f) {
        while (next < couples.size() && before(couples[next], f)) list.push_back({-1, int(next++), -1});
        list.push_back({f, -1, -1});
    }
    while (next < couples.size()) list.push_back({-1, int(next++), -1});
    const int nI = int(list.size());
    std::vector<Patch> newPatches;
    std::vector<int32_t> newBFacePatch;
    for (const Patch& p : patches) {
        if (p.name == spec.a || p.name == spec.b) continue;
        Patch q = p; q.bstart = int(list.size()) - nI; q.start = int(list.size());
        for (int i = 0; i < p.size; ++i) { list.push_back({p.start + i, -1, -1}); newBFacePatch.push_back(int(newPatches.size())); }
        newPatches.push_back(q);
    }
    if (!left.empty()) {
        Patch q; q.name = "nccWallPeriodic"; q.kind = PatchKind::Patch; q.bstart = int(list.size()) - nI; q.start = int(list.size()); q.size = int(left.size());
        for (size_t i = 0; i < left.size(); ++i) { list.push_back({left[i].face, -1, int(i)}); newBFacePatch.push_back(int(newPatches.size())); }
        newPatches.push_back(q);
    }

    const int nFn = int(list.size());
    std::vector<double> Cfn(3 * size_t(nFn)), Sfn(3 * size_t(nFn)), magn(nFn), wn(nFn, 1.0), dcn(nFn), ndcn(nFn), cvn(3 * size_t(nFn), 0.0);
    std::vector<int32_t> offn{0}, labn, own(nFn), nei(nI);
    per.face.assign(nFn, 0);
    for (int i = 0; i < nFn; ++i) {
        const NewFace& q = list[i];
        V3 S, x, cvec{0, 0, 0};
        int src;
        if (q.couple >= 0) {
            const Couple& c = couples[q.couple];
            S = c.S; x = c.Cf; src = c.labels; own[i] = c.own; nei[i] = c.nei; per.face[i] = 1;
            const V3 co = CC(c.own), cn = per.rotate(CC(c.nei));
            const double area = mag(S);
            const double down = std::fabs(dot(S, sub(x, co))), up = std::fabs(dot(S, sub(cn, x)));
            wn[i] = (down + up > 1e-300) ? up / (down + up) : 0.5;
            const V3 delta = sub(cn, co), nf = mul(1.0 / area, S);
            dcn[i] = 1.0 / mag(delta);
            ndcn[i] = 1.0 / std::max(dot(nf, delta), 0.05 * mag(delta));
            cvec = sub(nf, mul(ndcn[i], delta));
            per.pieces.push_back({i, c.a, c.b, c.aOwner, c.area});
        } else {
            src = q.old; x = FC(src); own[i] = owner[src];
            if (q.left >= 0) {
                S = left[q.left].S;
                const V3 nf = mul(1.0 / mag(S), S), d = sub(x, CC(own[i]));
                dcn[i] = ndcn[i] = 1.0 / std::max(std::fabs(dot(nf, d)), 0.05 * mag(d));
            } else {
                S = FA(src); wn[i] = weights[src]; dcn[i] = deltaCoeffs[src]; ndcn[i] = nonOrthDeltaCoeffs[src]; cvec = at(corrVec, nF, src);
                if (i < nI) nei[i] = neighbour[src];
            }
        }
        for (int d = 0; d < 3; ++d) { Cfn[size_t(d) * nFn + i] = x[d]; Sfn[size_t(d) * nFn + i] = S[d]; cvn[size_t(d) * nFn + i] = cvec[d]; }
        magn[i] = mag(S);
        labn.insert(labn.end(), faceLabels.begin() + faceOffsets[src], faceLabels.begin() + faceOffsets[src + 1]);
        offn.push_back(int32_t(labn.size()));
    }

    per.on = true;
    per.a.name = spec.a; per.a.size = pa.size; per.b.name = spec.b; per.b.size = pb.size;
    for (int i = 0; i < pa.size; ++i) per.a.area.push_back(magSf[pa.start + i]);
    for (int j = 0; j < pb.size; ++j) per.b.area.push_back(magSf[pb.start + j]);

    nFaces = nFn; nInternalFaces = nI;
    Cf.swap(Cfn); Sf.swap(Sfn); magSf.swap(magn); weights.swap(wn); deltaCoeffs.swap(dcn); nonOrthDeltaCoeffs.swap(ndcn); corrVec.swap(cvn);
    faceOffsets.swap(offn); faceLabels.swap(labn); owner.swap(own); neighbour.swap(nei);
    patches.swap(newPatches); bfacePatch.swap(newBFacePatch);
    periodic = std::move(per);
    std::printf("periodic: %s <-> %s, 180 degrees about %c: %d + %d faces -> %zu coupled faces, unmatched area %.3g%%\n",
                spec.a.c_str(), spec.b.c_str(), "xyz"[axis], pa.size, pb.size, periodic.pieces.size(), 100 * periodic.uncovered);
}

} // namespace gf
