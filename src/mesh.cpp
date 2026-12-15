// mesh.cpp: see mesh.hpp. Every formula mirrors the OpenFOAM v2512 source it is named after.
#include "mesh.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <omp.h>
#include <stdexcept>

namespace gf {

int Mesh::patchID(const std::string& n) const
{
    for (size_t i = 0; i < patches.size(); ++i) if (patches[i].name == n) return int(i);
    return -1;
}

void Mesh::read(const std::string& caseDir, const std::string& zoneName, bool wallDistance)
{
    const std::string pm = caseDir + "/constant/polyMesh/";
    points = readPointField(pm + "points");
    nPoints = int(points.size() / 3);
    readFaceCompactList(pm + "faces", faceOffsets, faceLabels);
    owner = readLabelList(pm + "owner");
    neighbour = readLabelList(pm + "neighbour");
    nFaces = int(owner.size());
    nInternalFaces = int(neighbour.size());
    if (int(faceOffsets.size()) != nFaces + 1) throw std::runtime_error("faces/owner size mismatch");
    nCells = 0;
    for (int f = 0; f < nFaces; ++f) nCells = std::max(nCells, owner[f] + 1);
    for (int f = 0; f < nInternalFaces; ++f) nCells = std::max(nCells, neighbour[f] + 1);
    for (int f = 0; f < nInternalFaces; ++f)
        if (!(owner[f] < neighbour[f])) throw std::runtime_error("mesh not upper-triangular (owner >= neighbour)");

    auto bnd = readBoundary(pm + "boundary");
    bfacePatch.assign(nBFaces(), -1);
    for (auto& b : bnd) {
        Patch p; p.name = b.name; p.start = b.startFace; p.size = b.nFaces; p.bstart = b.startFace - nInternalFaces;
        if (b.type == "wall") p.kind = PatchKind::Wall;
        else if (b.type == "patch") p.kind = PatchKind::Patch;
        else if (p.size != 0) throw std::runtime_error("unsupported patch type " + b.type + " (" + b.name + ")");
        else if (b.type.rfind("nonConformal", 0) != 0) throw std::runtime_error("unsupported patch type " + b.type + " (" + b.name + ")");
        if (p.size == 0) continue;
        for (int i = 0; i < p.size; ++i) bfacePatch[p.bstart + i] = int(patches.size());
        patches.push_back(p);
    }
    for (int b = 0; b < nBFaces(); ++b) if (bfacePatch[b] < 0) throw std::runtime_error("boundary face without patch");

    computeGeometry();
    couplePeriodic(caseDir);
    buildAddressing();
    if (zoneName.empty()) { zoneCell.assign(nCells, 0); mrfFace.assign(nFaces, 0); }
    else setMRF(zoneName, readCellZones(pm + "cellZones"));
    if (wallDistance) computeWallDistance();
    else { y.assign(nCells, 0); yB.assign(nBFaces(), 0); nearWallY.assign(nBFaces(), 0); nearWallYOF13.assign(nBFaces(), 0); }
}

// primitiveMeshTools::makeFaceCentresAndAreas / makeCellCentresAndVols, basicFvGeometryScheme
void Mesh::computeGeometry()
{
    const int nF = nFaces, nC = nCells;
    Cf.assign(3 * nF, 0); Sf.assign(3 * nF, 0); magSf.assign(nF, 0);
    auto P = [&](int i) { return V3{points[3 * i], points[3 * i + 1], points[3 * i + 2]}; };
#pragma omp parallel for schedule(static)
    for (int f = 0; f < nF; ++f) {
        const int s = faceOffsets[f], n = faceOffsets[f + 1] - s;
        V3 fc, fa;
        if (n == 3) {
            V3 a = P(faceLabels[s]), b = P(faceLabels[s + 1]), c = P(faceLabels[s + 2]);
            fc = mul(1.0 / 3.0, add(add(a, b), c));
            fa = mul(0.5, cross(sub(b, a), sub(c, a)));
        } else {
            V3 avg{0, 0, 0};
            for (int i = 0; i < n; ++i) avg = add(avg, P(faceLabels[s + i]));
            for (int d = 0; d < 3; ++d) avg[d] /= n;  // pointsAverage: avg /= n
            V3 sumN{0, 0, 0}, sumAc{0, 0, 0}; double sumA = 0;
            for (int i = 0; i < n; ++i) {
                V3 tp = P(faceLabels[s + i]), np = P(faceLabels[s + (i + 1) % n]);
                V3 c = add(add(tp, np), avg);
                V3 nn = cross(sub(np, tp), sub(avg, tp));
                double a = mag(nn);
                sumN = add(sumN, nn); sumA += a; sumAc = add(sumAc, mul(a, c));
            }
            if (sumA < 1e-300) { fc = avg; fa = {0, 0, 0}; }
            else { V3 t = mul(1.0 / 3.0, sumAc); fc = {t[0] / sumA, t[1] / sumA, t[2] / sumA}; fa = mul(0.5, sumN); }
        }
        for (int d = 0; d < 3; ++d) { Cf[d * nF + f] = fc[d]; Sf[d * nF + f] = fa[d]; }
        magSf[f] = mag(fa);
    }
    // cell centres and volumes: owner loop over all faces, then neighbour loop (same summation order as OpenFOAM)
    std::vector<V3> cEst(nC, V3{0, 0, 0}), cc(nC, V3{0, 0, 0});
    std::vector<int> nCF(nC, 0);
    std::vector<double> vol(nC, 0.0);
    auto FC = [&](int f) { return V3{Cf[f], Cf[nF + f], Cf[2 * nF + f]}; };
    auto FA = [&](int f) { return V3{Sf[f], Sf[nF + f], Sf[2 * nF + f]}; };
    for (int f = 0; f < nF; ++f) ++nCF[owner[f]];
    for (int f = 0; f < nInternalFaces; ++f) ++nCF[neighbour[f]];
    for (int f = 0; f < nF; ++f) cEst[owner[f]] = add(cEst[owner[f]], FC(f));
    for (int f = 0; f < nInternalFaces; ++f) cEst[neighbour[f]] = add(cEst[neighbour[f]], FC(f));
    for (int c = 0; c < nC; ++c) for (int d = 0; d < 3; ++d) cEst[c][d] /= nCF[c];
    for (int f = 0; f < nF; ++f) {
        V3 fc = FC(f), fa = FA(f); const int o = owner[f];
        double pyr3Vol = dot(fa, sub(fc, cEst[o]));
        V3 pc = add(mul(3.0 / 4.0, fc), mul(1.0 / 4.0, cEst[o]));
        cc[o] = add(cc[o], mul(pyr3Vol, pc)); vol[o] += pyr3Vol;
    }
    for (int f = 0; f < nInternalFaces; ++f) {
        V3 fc = FC(f), fa = FA(f); const int nb = neighbour[f];
        double pyr3Vol = dot(fa, sub(cEst[nb], fc));
        V3 pc = add(mul(3.0 / 4.0, fc), mul(1.0 / 4.0, cEst[nb]));
        cc[nb] = add(cc[nb], mul(pyr3Vol, pc)); vol[nb] += pyr3Vol;
    }
    C.assign(3 * nC, 0); V.assign(nC, 0);
    for (int c = 0; c < nC; ++c) {
        V3 x = std::fabs(vol[c]) > 1e-300 ? V3{cc[c][0] / vol[c], cc[c][1] / vol[c], cc[c][2] / vol[c]} : cEst[c];
        for (int d = 0; d < 3; ++d) C[d * nC + c] = x[d];
        V[c] = vol[c] * (1.0 / 3.0);
    }
    auto CC = [&](int c) { return V3{C[c], C[nC + c], C[2 * nC + c]}; };

    // surface interpolation geometry
    weights.assign(nF, 1.0); deltaCoeffs.assign(nF, 0); nonOrthDeltaCoeffs.assign(nF, 0); corrVec.assign(3 * nF, 0);
#pragma omp parallel for schedule(static)
    for (int f = 0; f < nInternalFaces; ++f) {
        V3 fc = FC(f), fa = FA(f), co = CC(owner[f]), cn = CC(neighbour[f]);
        double SfdOwn = std::fabs(dot(fa, sub(fc, co)));
        double SfdNei = std::fabs(dot(fa, sub(cn, fc)));
        weights[f] = (std::fabs(SfdOwn + SfdNei) > 1e-300) ? SfdNei / (SfdOwn + SfdNei) : 0.5;
        V3 delta = sub(cn, co);
        deltaCoeffs[f] = 1.0 / mag(delta);
        V3 unitArea = {fa[0] / magSf[f], fa[1] / magSf[f], fa[2] / magSf[f]};
        double nod = 1.0 / std::max(dot(unitArea, delta), 0.05 * mag(delta));
        nonOrthDeltaCoeffs[f] = nod;
        for (int d = 0; d < 3; ++d) corrVec[d * nF + f] = unitArea[d] - delta[d] * nod;
    }
#pragma omp parallel for schedule(static)
    for (int f = nInternalFaces; f < nF; ++f) {
        V3 fc = FC(f), fa = FA(f), co = CC(owner[f]);
        V3 nHat = {fa[0] / magSf[f], fa[1] / magSf[f], fa[2] / magSf[f]};
        V3 d0 = sub(fc, co);
        // fvPatch::delta() = nf*(nf & (Cf - Cn))
        V3 delta = {nHat[0] * dot(nHat, d0), nHat[1] * dot(nHat, d0), nHat[2] * dot(nHat, d0)};
        weights[f] = 1.0;
        deltaCoeffs[f] = 1.0 / mag(delta);
        nonOrthDeltaCoeffs[f] = 1.0 / std::max(dot(nHat, delta), 0.05 * mag(delta));
    }
}

void Mesh::buildAddressing()
{
    const int nC = nCells;
    std::vector<int> cnt(nC + 1, 0);
    for (int f = 0; f < nFaces; ++f) ++cnt[owner[f] + 1];
    for (int f = 0; f < nInternalFaces; ++f) ++cnt[neighbour[f] + 1];
    cellFaceStart.assign(nC + 1, 0);
    for (int c = 0; c < nC; ++c) cellFaceStart[c + 1] = cellFaceStart[c] + cnt[c + 1];
    cellFaces.assign(cellFaceStart[nC], 0);
    std::vector<int> pos(cellFaceStart.begin(), cellFaceStart.end() - 1);
    // increasing face index per cell (faces visited in index order)
    for (int f = 0; f < nFaces; ++f) {
        cellFaces[pos[owner[f]]++] = f;
        if (f < nInternalFaces) cellFaces[pos[neighbour[f]]++] = f;
    }
    // off-diagonal CSR
    rowStart.assign(nC + 1, 0);
    for (int f = 0; f < nInternalFaces; ++f) { ++rowStart[owner[f] + 1]; ++rowStart[neighbour[f] + 1]; }
    for (int c = 0; c < nC; ++c) rowStart[c + 1] += rowStart[c];
    const int nnz = rowStart[nC];
    colIdx.assign(nnz, 0); nzFace.assign(nnz, 0); nzUpper.assign(nnz, 0);
    std::vector<int> rp(rowStart.begin(), rowStart.end() - 1);
    for (int f = 0; f < nInternalFaces; ++f) {
        const int o = owner[f], n = neighbour[f];
        int k = rp[o]++; colIdx[k] = n; nzFace[k] = f; nzUpper[k] = 1;   // row owner: upper[f]*x[nei]
        k = rp[n]++; colIdx[k] = o; nzFace[k] = f; nzUpper[k] = 0;       // row nei: lower[f]*x[own]
    }
}

void Mesh::setMRF(const std::string& zoneName, const std::map<std::string, std::vector<int32_t>>& zones)
{
    zoneCell.assign(nCells, 0); mrfFace.assign(nFaces, 0);
    auto it = zones.find(zoneName);
    if (it == zones.end()) throw std::runtime_error("cellZone " + zoneName + " not found");
    for (int c : it->second) zoneCell[c] = 1;
    for (int f = 0; f < nInternalFaces; ++f) if (zoneCell[owner[f]] || zoneCell[neighbour[f]]) mrfFace[f] = 1;
    for (int f = nInternalFaces; f < nFaces; ++f) if (zoneCell[owner[f]]) mrfFace[f] = 1;  // no coupled / excluded patches
}

// ------------------------------------------------------------------ wall distance
namespace {
// closest point on triangle (Ericson, Real-Time Collision Detection 5.1.5): distance only
double triDist(const V3& p, const V3& a, const V3& b, const V3& c)
{
    V3 ab = sub(b, a), ac = sub(c, a), ap = sub(p, a);
    double d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0 && d2 <= 0) return mag(ap);
    V3 bp = sub(p, b); double d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0 && d4 <= d3) return mag(bp);
    double vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) { double v = d1 / (d1 - d3); return mag(sub(p, add(a, mul(v, ab)))); }
    V3 cp = sub(p, c); double d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0 && d5 <= d6) return mag(cp);
    double vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) { double w = d2 / (d2 - d6); return mag(sub(p, add(a, mul(w, ac)))); }
    double va = d3 * d6 - d5 * d4;
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
        double w = (d4 - d3) / ((d4 - d3) + (d5 - d6)); return mag(sub(p, add(b, mul(w, sub(c, b)))));
    }
    double den = 1.0 / (va + vb + vc), v = vb * den, w = vc * den;
    return mag(sub(p, add(a, add(mul(v, ab), mul(w, ac)))));
}

struct KdTree {
    std::vector<V3> pts; std::vector<int> idx;
    struct Node { int lo, hi, axis, left, right; double split; };
    std::vector<Node> nodes;
    int build(int lo, int hi, int depth)
    {
        Node n{lo, hi, -1, -1, -1, 0};
        if (hi - lo <= 8) { nodes.push_back(n); return int(nodes.size()) - 1; }
        V3 mn = pts[idx[lo]], mx = mn;
        for (int i = lo; i < hi; ++i) for (int d = 0; d < 3; ++d) { mn[d] = std::min(mn[d], pts[idx[i]][d]); mx[d] = std::max(mx[d], pts[idx[i]][d]); }
        int ax = 0; for (int d = 1; d < 3; ++d) if (mx[d] - mn[d] > mx[ax] - mn[ax]) ax = d;
        int mid = (lo + hi) / 2;
        std::nth_element(idx.begin() + lo, idx.begin() + mid, idx.begin() + hi, [&](int a, int b) { return pts[a][ax] < pts[b][ax]; });
        n.axis = ax; n.split = pts[idx[mid]][ax];
        int me = int(nodes.size()); nodes.push_back(n);
        int l = build(lo, mid, depth + 1), r = build(mid, hi, depth + 1);
        nodes[me].left = l; nodes[me].right = r;
        return me;
    }
    void init(std::vector<V3> p) { pts = std::move(p); idx.resize(pts.size()); std::iota(idx.begin(), idx.end(), 0); nodes.reserve(pts.size() / 2); build(0, int(pts.size()), 0); }
    void nearest(int ni, const V3& q, double& best2, int& bi) const
    {
        const Node& n = nodes[ni];
        if (n.axis < 0) {
            for (int i = n.lo; i < n.hi; ++i) { V3 d = sub(q, pts[idx[i]]); double d2 = dot(d, d); if (d2 < best2) { best2 = d2; bi = idx[i]; } }
            return;
        }
        double diff = q[n.axis] - n.split;
        int first = diff < 0 ? n.left : n.right, second = diff < 0 ? n.right : n.left;
        nearest(first, q, best2, bi);
        if (diff * diff < best2) nearest(second, q, best2, bi);
    }
};
} // namespace

void Mesh::computeWallDistance()
{
    const int nC = nCells, nB = nBFaces();
    // combined wall patch (all wall patches, in patch order)
    std::vector<int> wallFaces;
    for (auto& p : patches) if (p.kind == PatchKind::Wall) for (int i = 0; i < p.size; ++i) wallFaces.push_back(p.start + i);
    y.assign(nC, 1e15); yB.assign(nB, 0.0); nearWallY.assign(nB, 0.0);
    if (wallFaces.empty()) return;
    const int nW = int(wallFaces.size());
    auto P = [&](int i) { return V3{points[3 * i], points[3 * i + 1], points[3 * i + 2]}; };
    auto FC = [&](int f) { return V3{Cf[f], Cf[nFaces + f], Cf[2 * nFaces + f]}; };
    auto CC = [&](int c) { return V3{C[c], C[nC + c], C[2 * nC + c]}; };
    // face::nearestPoint: triangle directly, else fan about face centre
    auto faceDist = [&](int f, const V3& p) {
        const int s = faceOffsets[f], n = faceOffsets[f + 1] - s;
        if (n == 3) return triDist(p, P(faceLabels[s]), P(faceLabels[s + 1]), P(faceLabels[s + 2]));
        V3 ctr = FC(f); double best = 1e300;
        for (int i = 0; i < n; ++i) best = std::min(best, triDist(p, P(faceLabels[s + i]), P(faceLabels[s + (i + 1) % n]), ctr));
        return best;
    };
    // wall point -> wall faces
    std::vector<int> ptStart(nPoints + 1, 0);
    for (int w = 0; w < nW; ++w) { int f = wallFaces[w]; for (int j = faceOffsets[f]; j < faceOffsets[f + 1]; ++j) ++ptStart[faceLabels[j] + 1]; }
    for (int i = 0; i < nPoints; ++i) ptStart[i + 1] += ptStart[i];
    std::vector<int> ptFaces(ptStart[nPoints]); { std::vector<int> pp(ptStart.begin(), ptStart.end() - 1);
        for (int w = 0; w < nW; ++w) { int f = wallFaces[w]; for (int j = faceOffsets[f]; j < faceOffsets[f + 1]; ++j) ptFaces[pp[faceLabels[j]]++] = f; } }
    auto pointNbrFaces = [&](int f, std::vector<int>& out) {
        out.clear(); out.push_back(f);
        for (int j = faceOffsets[f]; j < faceOffsets[f + 1]; ++j) { int pt = faceLabels[j];
            for (int k = ptStart[pt]; k < ptStart[pt + 1]; ++k) if (std::find(out.begin(), out.end(), ptFaces[k]) == out.end()) out.push_back(ptFaces[k]); }
    };
    std::vector<int> nearFace;
    std::vector<char> nearFlip;
    // 1) meshWave (FaceCellWave<wallPoint>, serial, propagationTol 0.01): exact replica of the propagation order,
    //    including wallPoint::update's absolute "diff < SMALL" rejection on squared distances.
    {
        const double SMALLV = 1e-15, tol = 0.01;
        // primitiveMesh::cells(): owner faces (all faces, ascending) then neighbour faces (ascending)
        std::vector<int> cs(nC + 1, 0);
        for (int f = 0; f < nFaces; ++f) ++cs[owner[f] + 1];
        for (int f = 0; f < nInternalFaces; ++f) ++cs[neighbour[f] + 1];
        for (int c = 0; c < nC; ++c) cs[c + 1] += cs[c];
        std::vector<int> cf(cs[nC]); { std::vector<int> pp(cs.begin(), cs.end() - 1);
            for (int f = 0; f < nFaces; ++f) cf[pp[owner[f]]++] = f;
            for (int f = 0; f < nInternalFaces; ++f) cf[pp[neighbour[f]]++] = f; }
        std::vector<V3> fOrig(nFaces, V3{1e300, 1e300, 1e300}), cOrig(nC, V3{1e300, 1e300, 1e300});
        std::vector<double> fD2(nFaces, -1.0), cD2(nC, -1.0);
        std::vector<char> fChanged(nFaces, 0), cChanged(nC, 0);
        std::vector<int> fWall(nFaces, -1), cWall(nC, -1);   // nearest wall face (wallDistAddressing)
        std::vector<char> fFlip(nFaces, 0), cFlip(nC, 0);    // that wall is seen through the periodic boundary
        auto per = [&](int f) { return periodic.on && periodic.face[f]; };
        std::vector<int> changedFaces, changedCells;
        auto update = [&](double& d2, V3& orig, const V3& pt, const V3& o2) {
            V3 dv = sub(pt, o2); const double dist2 = dot(dv, dv);
            if (!(d2 > -SMALLV)) { d2 = dist2; orig = o2; return true; }
            const double diff = d2 - dist2;
            if (diff < 0) return false;
            if ((diff < SMALLV) || ((d2 > SMALLV) && (diff / d2 < tol))) return false;
            d2 = dist2; orig = o2; return true;
        };
        for (int w = 0; w < nW; ++w) { int f = wallFaces[w]; fOrig[f] = FC(f); fWall[f] = f; fD2[f] = 0.0; fChanged[f] = 1; changedFaces.push_back(f); }
        for (int iter = 0; iter < nC + 1; ++iter) {
            for (int f : changedFaces) {
                const V3 o = fOrig[f];
                int cells2[2] = {owner[f], f < nInternalFaces ? neighbour[f] : -1};
                for (int c : cells2) {
                    if (c < 0) continue;
                    const bool across = per(f) && c != owner[f];   // a periodic face is stored in its owner's frame
                    const V3 oc = across ? periodic.rotate(o) : o;
                    if (cOrig[c] == oc) continue;
                    if (update(cD2[c], cOrig[c], CC(c), oc)) { cWall[c] = fWall[f]; cFlip[c] = fFlip[f] ^ char(across); if (!cChanged[c]) { cChanged[c] = 1; changedCells.push_back(c); } }
                }
                fChanged[f] = 0;
            }
            changedFaces.clear();
            if (changedCells.empty()) break;
            for (int c : changedCells) {
                const V3 o = cOrig[c];
                for (int k = cs[c]; k < cs[c + 1]; ++k) {
                    int f = cf[k];
                    const bool across = per(f) && c != owner[f];
                    const V3 of = across ? periodic.rotate(o) : o;
                    if (fOrig[f] == of) continue;
                    if (update(fD2[f], fOrig[f], FC(f), of)) { fWall[f] = cWall[c]; fFlip[f] = cFlip[c] ^ char(across); if (!fChanged[f]) { fChanged[f] = 1; changedFaces.push_back(f); } }
                }
                cChanged[c] = 0;
            }
            changedCells.clear();
            if (changedFaces.empty()) break;
        }
        for (int c = 0; c < nC; ++c) y[c] = cD2[c] > -SMALLV ? std::sqrt(cD2[c]) : cD2[c];
        nearFace = cWall;
        nearFlip = cFlip;
        // wall patches: fixedValue (wave patch distance sqrt(d2) + SMALL); other patches: zeroGradient
        for (int b = 0; b < nB; ++b) { int f = nInternalFaces + b;
            yB[b] = patches[bfacePatch[b]].kind == PatchKind::Wall ? (fD2[f] > -SMALLV ? std::sqrt(fD2[f]) + 1e-15 : fD2[f]) : -1.0; }
    }
    // 2) correctBoundaryCells: wall-face cells (last face wins, as in OpenFOAM), then point cells not yet set
    std::vector<char> found(nC, 0);
    {
        std::vector<double> dist(nW); std::vector<int> nb, distFace(nW);
#pragma omp parallel for schedule(dynamic, 256) private(nb)
        for (int w = 0; w < nW; ++w) {
            int f = wallFaces[w]; V3 cc = CC(owner[f]); pointNbrFaces(f, nb);
            double d = 1e300; int best = f; for (int g : nb) { const double dg = faceDist(g, cc); if (dg < d) { d = dg; best = g; } }
            dist[w] = d; distFace[w] = best;
        }
        for (int w = 0; w < nW; ++w) { int c = owner[wallFaces[w]]; y[c] = dist[w]; nearFace[c] = distFace[w]; nearFlip[c] = 0; found[c] = 1; }
        // nearWallDist: same smallestDist for the face's own cell
        for (int w = 0; w < nW; ++w) nearWallY[wallFaces[w] - nInternalFaces] = dist[w];
    }
    {
        // point -> cells
        std::vector<int> pcStart(nPoints + 1, 0);
        std::vector<char> isWallPt(nPoints, 0);
        for (int i = 0; i < nPoints; ++i) isWallPt[i] = ptStart[i + 1] > ptStart[i];
        // wall points in order of first appearance in the wall faces (PrimitivePatch::meshPoints order)
        std::vector<int> meshPoints; { std::vector<char> seen(nPoints, 0);
            for (int w = 0; w < nW; ++w) { int f = wallFaces[w]; for (int j = faceOffsets[f]; j < faceOffsets[f + 1]; ++j) if (!seen[faceLabels[j]]) { seen[faceLabels[j]] = 1; meshPoints.push_back(faceLabels[j]); } } }
        // cells using each wall point (via faces)
        std::vector<std::vector<int>> pc(nPoints);
        for (int f = 0; f < nFaces; ++f) for (int j = faceOffsets[f]; j < faceOffsets[f + 1]; ++j) {
            int pt = faceLabels[j]; if (!isWallPt[pt]) continue;
            auto add1 = [&](int c) { auto& v = pc[pt]; if (std::find(v.begin(), v.end(), c) == v.end()) v.push_back(c); };
            add1(owner[f]); if (f < nInternalFaces) add1(neighbour[f]);
        }
        for (auto& v : pc) std::sort(v.begin(), v.end());
        for (int pt : meshPoints) for (int c : pc[pt]) if (!found[c]) {
            double d = 1e300; V3 cc = CC(c);
            for (int k = ptStart[pt]; k < ptStart[pt + 1]; ++k) { const double dk = faceDist(ptFaces[k], cc); if (dk < d) { d = dk; nearFace[c] = ptFaces[k]; nearFlip[c] = 0; } }
            y[c] = d; found[c] = 1;
        }
    }
    for (int b = 0; b < nB; ++b) if (patches[bfacePatch[b]].kind != PatchKind::Wall) yB[b] = y[owner[nInternalFaces + b]];
    // 3) OpenFOAM-13 nearWallDist, for the post-processing only (yPlus): the meshWave distance corrected by
    //    fvPatchDistWave::correct with FvWallInfo<wallFace> and 2 corrections, i.e. FvFaceCellWave::iterate(1) then
    //    faceToCell(). Unlike nearWallY (v2512 cellDistFuncs::smallestDist over the point-neighbour wall faces) the
    //    wall-adjacent cell sees its own wall faces, then those that reach it through a neighbouring cell's faces.
    //    wallFace::update: distance to the stored wall face, kept unless the new one is smaller by more than 1 %.
    nearWallYOF13.assign(nB, 0.0);
    {
        struct WI { int wall = -1; char flip = 0; double d2 = -1; };   // nearest wall face, seen through the periodic boundary?, distance^2
        const double SMALLV = 1e-15, tol = 0.01;
        std::vector<int> cs(nC + 1, 0);   // primitiveMesh::cells(): owner faces (ascending) then neighbour faces (ascending)
        for (int f = 0; f < nFaces; ++f) ++cs[owner[f] + 1];
        for (int f = 0; f < nInternalFaces; ++f) ++cs[neighbour[f] + 1];
        for (int c = 0; c < nC; ++c) cs[c + 1] += cs[c];
        std::vector<int> cf(cs[nC]); { std::vector<int> pp(cs.begin(), cs.end() - 1);
            for (int f = 0; f < nFaces; ++f) cf[pp[owner[f]]++] = f;
            for (int f = 0; f < nInternalFaces; ++f) cf[pp[neighbour[f]]++] = f; }
        std::vector<WI> fI(nFaces), cI(nC);
        std::vector<char> fCh(nFaces, 0), cCh(nC, 0);
        std::vector<int> chF, chC;
        auto per = [&](int f) { return periodic.on && periodic.face[f]; };
        auto update = [&](WI& t, const V3& pt, int wall, char flip) {
            const double d = faceDist(wall, flip ? periodic.rotate(pt) : pt), d2 = d * d;   // the 180 degree rotation is its own inverse
            if (t.d2 > -SMALLV) {
                const double diff = t.d2 - d2;
                if (diff < 0) return false;
                if (diff < SMALLV || (t.d2 > SMALLV && diff / t.d2 < tol)) return false;
            }
            t.wall = wall; t.flip = flip; t.d2 = d2; return true;
        };
        auto same = [&](const WI& a, int wall, char flip) { return a.d2 > -SMALLV && a.wall == wall && a.flip == flip; };
        auto faceToCell = [&]() {
            for (int f : chF) {
                fCh[f] = 0;
                for (int k = 0; k < 2; ++k) {
                    const int c = k == 0 ? owner[f] : (f < nInternalFaces ? neighbour[f] : -1);
                    if (c < 0) continue;
                    const char fl = fI[f].flip ^ char(per(f) && k == 1);
                    if (same(cI[c], fI[f].wall, fl)) continue;
                    if (update(cI[c], CC(c), fI[f].wall, fl) && !cCh[c]) { cCh[c] = 1; chC.push_back(c); }
                }
            }
            chF.clear();
        };
        auto cellToFace = [&]() {
            for (int c : chC) {
                for (int k = cs[c]; k < cs[c + 1]; ++k) {
                    const int g = cf[k];
                    const char fl = cI[c].flip ^ char(per(g) && c != owner[g]);
                    if (same(fI[g], cI[c].wall, fl)) continue;
                    if (update(fI[g], FC(g), cI[c].wall, fl) && !fCh[g]) { fCh[g] = 1; chF.push_back(g); }
                }
                cCh[c] = 0;
            }
            chC.clear();
        };
        for (int f : wallFaces) { fI[f] = WI{f, 0, 0.0}; fCh[f] = 1; chF.push_back(f); }
        faceToCell();
        if (!chC.empty()) cellToFace();   // iterate(1): one faceToCell and one cellToFace
        faceToCell();                     // the final faceToCell() of the correction
        for (int f : wallFaces) nearWallYOF13[f - nInternalFaces] = cI[owner[f]].d2 > -SMALLV ? std::sqrt(cI[owner[f]].d2) : 1e15;
    }
    // IDDES filter width: maxDeltaxyz and the wall-normal face-to-face span of IDDESDelta.
    // Deliberate difference from OpenFOAM v2512: there cellDistFuncs::correctBoundaryCells stores a patch-local
    // index as a mesh face index, so cells with a wall face take the normal of an unrelated face. Used here: the
    // normal of the nearest wall face.
    hFace.assign(nC, 0.0); wallSpan.assign(nC, 0.0);
    for (int c = 0; c < nC; ++c) {
        V3 n{0, 0, 0};
        if (nearFace[c] >= 0) { const int w = nearFace[c]; for (int d = 0; d < 3; ++d) n[d] = Sf[size_t(d) * nFaces + w] / magSf[w] * (nearFlip[c] ? periodic.sign[d] : 1.0); }
        double lo = 1e300, hi = -1e300, h = 0.0;
        const V3 cc = CC(c);
        for (int q = cellFaceStart[c]; q < cellFaceStart[c + 1]; ++q) {
            const int g = cellFaces[q];
            const bool across = periodic.on && periodic.face[g] && owner[g] != c;
            const V3 fc = across ? periodic.rotate(FC(g)) : FC(g);
            double dist = 0.0, s = 0.0;
            for (int d = 0; d < 3; ++d) { dist += Sf[size_t(d) * nFaces + g] / magSf[g] * (across ? periodic.sign[d] : 1.0) * (fc[d] - cc[d]); s += n[d] * fc[d]; }
            h = std::max(h, std::fabs(dist)); lo = std::min(lo, s); hi = std::max(hi, s);
        }
        hFace[c] = h; wallSpan[c] = hi - lo;
    }
}

} // namespace gf
