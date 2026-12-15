// fvcore.cuh: device mesh, fields, boundary conditions and finite-volume operators.
// Every operator reproduces the OpenFOAM v2512 implementation named in its comment, including the
// floating-point expression forms (e.g. linear interpolation as w*(P - N) + N).
#pragma once
#include "gpu.cuh"
#include "mesh.hpp"
#include "solver_ctl.hpp"

#include <cstdint>

namespace gf {

// ------------------------------------------------------------------ device mesh (POD view)
struct DM {
    int nC, nI, nF, nB;
    const int *own, *nei;              // own: nF, nei: nI
    const int *cfs, *cf;               // cell -> faces CSR (face index order)
    const int *rowStart, *colIdx, *nzFace; const int8_t* nzUp;
    const double *Sf, *magSf, *Cf;     // SoA, nF
    const double *C, *V;               // SoA, nC
    const double *w, *dc, *ndc, *cv;   // nF (cv SoA)
    const int* bPatch;                 // nB
    const int8_t *zone, *mrfFace;      // nC, nF
    const double *y, *yB, *nwy;        // nC, nB, nB
    const double* nwyOF13;             // nB: nwy by the OpenFOAM-13 nearWallDist (post-processing)
    const double* cornerW;             // nB: 1/(wall faces of owner cell), wall faces only
    __device__ double sf(int d, int f) const { return Sf[d * nF + f]; }
    __device__ double cfc(int d, int f) const { return Cf[d * nF + f]; }
    __device__ double cc(int d, int c) const { return C[d * nC + c]; }
    __device__ double nf(int d, int f) const { return Sf[d * nF + f] / magSf[f]; }
    __device__ V3 faceCentre(long f) const { return at(Cf, nF, f); }
    __device__ V3 cellCentre(long c) const { return at(C, nC, c); }
    // half-domain periodicity (Periodic in mesh.hpp). Without it all of these are the plain neighbour values.
    const int8_t* cyc = nullptr;       // nF
    double rs[3] = {1, 1, 1}, rx[3] = {0, 0, 0};
    __device__ bool per(int f) const { return cyc && cyc[f]; }
    __device__ double sg(int d, int f) const { return per(f) ? rs[d] : 1.0; }                      // vector component d
    __device__ double cfN(int d, int f) const { return per(f) ? rx[d] + rs[d] * cfc(d, f) : cfc(d, f); }   // face centre, neighbour frame
    __device__ double ccN(int d, int f) const { return per(f) ? rx[d] + rs[d] * cc(d, nei[f]) : cc(d, nei[f]); }  // neighbour centre, owner frame
};

struct DeviceMesh {
    DArray<int> own, nei, cfs, cf, rowStart, colIdx, nzFace, bPatch;
    DArray<int8_t> nzUp, zone, mrfFace, cyc;
    DArray<double> Sf, magSf, Cf, C, V, w, dc, ndc, cv, y, yB, nwy, nwyOF13, cornerW;
    DM view{};
    void upload(const Mesh& m)
    {
        own.upload(m.owner); nei.upload(m.neighbour); cfs.upload(m.cellFaceStart); cf.upload(m.cellFaces);
        rowStart.upload(m.rowStart); colIdx.upload(m.colIdx); nzFace.upload(m.nzFace); bPatch.upload(m.bfacePatch);
        nzUp.upload(m.nzUpper); zone.upload(m.zoneCell); mrfFace.upload(m.mrfFace);
        Sf.upload(m.Sf); magSf.upload(m.magSf); Cf.upload(m.Cf); C.upload(m.C); V.upload(m.V);
        w.upload(m.weights); dc.upload(m.deltaCoeffs); ndc.upload(m.nonOrthDeltaCoeffs); cv.upload(m.corrVec);
        y.upload(m.y); yB.upload(m.yB); nwy.upload(m.nearWallY); nwyOF13.upload(m.nearWallYOF13);
        // omegaWallFunction cornerWeights: 1/(number of omegaWallFunction faces of the cell); all walls use it here
        std::vector<int> cnt(m.nCells, 0); std::vector<double> cw(m.nBFaces(), 0.0);
        for (auto& p : m.patches) if (p.kind == PatchKind::Wall) for (int i = 0; i < p.size; ++i) ++cnt[m.owner[p.start + i]];
        for (auto& p : m.patches) if (p.kind == PatchKind::Wall) for (int i = 0; i < p.size; ++i) { cw[p.bstart + i] = 1.0 / cnt[m.owner[p.start + i]]; }
        cornerW.upload(cw);
        view = DM{m.nCells, m.nInternalFaces, m.nFaces, m.nBFaces(), own, nei, cfs, cf, rowStart, colIdx, nzFace, nzUp,
                  Sf, magSf, Cf, C, V, w, dc, ndc, cv, bPatch, zone, mrfFace, y, yB, nwy, nwyOF13, cornerW};
        if (m.periodic.on) {
            cyc.upload(m.periodic.face); view.cyc = cyc;
            for (int d = 0; d < 3; ++d) { view.rs[d] = m.periodic.sign[d]; view.rx[d] = m.periodic.offset[d]; }
        }
    }
};

// ------------------------------------------------------------------ boundary conditions
enum BCKind : int8_t {
    BC_FIXED = 0, BC_ZEROGRAD = 1, BC_INLETOUTLET = 2, BC_PIOV = 3, BC_CALC = 4,
    BC_TOTALP = 5, BC_KLOWRE = 6, BC_OMEGAWF = 7, BC_NUTLOWRE = 8,
    BC_NUTSPALDING = 10,   // nutUSpaldingWallFunction
    BC_SLIPMOVE = 9    // OpenFOAM-13 movingWallSlipVelocity (U only): normal velocity ref, tangential zero gradient
};
__host__ __device__ inline bool fixedLike(int8_t k) { return k == BC_FIXED || k == BC_TOTALP || k == BC_KLOWRE || k == BC_OMEGAWF || k == BC_NUTLOWRE || k == BC_NUTSPALDING; }

// A volume field with nComp components: internal (SoA nComp*nC) + boundary values (SoA nComp*nB)
// + per-face BC kind, reference values (inletValue / p0, SoA) and stored valueFraction (mixed BCs).
struct Field {
    int nComp = 1;
    GradSpec gs;                      // gradient scheme of grad(<this field>)
    DArray<double> in, b, ref, vf;
    DArray<int8_t> kind;
    std::vector<int8_t> hkind;
    void alloc(int nc, int nC, int nB) { nComp = nc; in.alloc(size_t(nc) * nC); b.alloc(size_t(nc) * nB); ref.alloc(size_t(nc) * nB); vf.alloc(nB); in.zero(); b.zero(); ref.zero(); vf.zero(); }
};

// device view of a field
struct FV {
    int nComp, nC, nB;
    double *in, *b; const double *ref; double* vf; const int8_t* kind;
    __device__ double I(int c, int i) const { return in[c * nC + i]; }
    __device__ double B(int c, int j) const { return b[c * nB + j]; }
};
inline FV view(Field& f, const DM& m) { return FV{f.nComp, m.nC, m.nB, f.in, f.b, f.ref, f.vf, f.kind}; }

// ------------------------------------------------------------------ face interpolation
// linear interpolation to internal face f: w*(P - N) + N
__device__ inline double faceLerp(const DM& m, long f, double P, double N) { return m.w[f] * (P - N) + N; }
// surface value of face f: cell(c) interpolated on internal faces, boundary(j) on boundary faces
template <class Cell, class Boundary>
__device__ inline double faceValue(const DM& m, long f, Cell cell, Boundary boundary)
{
    return f < m.nI ? faceLerp(m, f, cell(m.own[f]), cell(m.nei[f])) : boundary(f - m.nI);
}
// fvc::flux(U) = Sf & interpolate(U); u: 3*nC, ub: 3*nB. The neighbour value is turned into the owner frame.
__device__ inline double faceFlux(const DM& m, long f, const double* u, const double* ub)
{
    if (f < m.nI) {
        const int P = m.own[f], N = m.nei[f];
        double s = 0.0;
        for (int d = 0; d < 3; ++d) s += m.sf(d, f) * faceLerp(m, f, u[size_t(d) * m.nC + P], m.sg(d, f) * u[size_t(d) * m.nC + N]);
        return s;
    }
    const long j = f - m.nI;
    return m.sf(0, f) * ub[j] + m.sf(1, f) * ub[m.nB + j] + m.sf(2, f) * ub[2 * size_t(m.nB) + j];
}

// ------------------------------------------------------------------ faces of a cell (increasing face index)
// f(face, cellIsOwner) for every internal face
template <class F>
__device__ inline void forInternalFaces(const DM& m, long c, F f)
{
    for (int k = m.cfs[c]; k < m.cfs[c + 1]; ++k) { const int face = m.cf[k]; if (face < m.nI) f(face, m.own[face] == c); }
}
// f(face, j) for every boundary face, j its boundary index
template <class F>
__device__ inline void forBoundaryFaces(const DM& m, long c, F f)
{
    for (int k = m.cfs[c]; k < m.cfs[c + 1]; ++k) { const int face = m.cf[k]; if (face >= m.nI) f(face, face - m.nI); }
}
// sum of the outward face values: +ssf where the cell owns the face (or boundary), -ssf where it is the
// neighbour. component >= 0: ssf is that vector component, stored in the owner frame.
__device__ inline double faceSum(const DM& m, long c, const double* ssf, int component = -1)
{
    double s = 0.0;
    for (int k = m.cfs[c]; k < m.cfs[c + 1]; ++k) {
        const int f = m.cf[k];
        if (f >= m.nI || m.own[f] == c) s += ssf[f];
        else s -= (component < 0 ? 1.0 : m.sg(component, f)) * ssf[f];
    }
    return s;
}
// nutUSpaldingWallFunction::calcUTau: Newton iteration for u_tau on Spalding's law at one wall face, seeded with the
// current wall nut. y: near-wall distance, magUp: |U_cell - U_wall|, magGradU: |snGrad(U)|
__device__ inline double spaldingUTau(double nutw, double nu, double y, double magUp, double magGradU, double kappa, double E)
{
    double ut = sqrt((nutw + nu) * magGradU), uTau = 0.0;
    if (ut > ROOTVSMALL) {
        int it = 0; double err;
        do {
            const double kUu = fmin(kappa * magUp / ut, 50.0), fkUu = exp(kUu) - 1 - kUu * (1 + 0.5 * kUu);
            const double fn = -ut * y / nu + magUp / ut + 1.0 / E * (fkUu - 1.0 / 6.0 * kUu * (kUu * kUu));
            const double df = y / nu + magUp / (ut * ut) + 1.0 / E * kUu * fkUu / ut;
            const double un = ut + fn / df;
            err = fabs((ut - un) / ut);
            ut = un;
        } while (ut > ROOTVSMALL && err > 0.01 && ++it < 10);
        uTau = fmax(0.0, ut);
    }
    return uTau;
}
// gradient tensor (9 components of n values each) of element i
__device__ inline void loadTensor(const double* g, size_t n, long i, double t[9])
{
    for (int q = 0; q < 9; ++q) t[q] = g[size_t(q) * n + i];
}

// pressureInletOutletVelocity: valueFraction = neg(phi)*(I - sqr(n)) ; T = I - vf
__device__ inline void piovT(const DM& m, int f, double negPhi, double T[3][3], double diagSq[3])
{
    double n[3] = {m.nf(0, f), m.nf(1, f), m.nf(2, f)};
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
        double vfij = negPhi * ((i == j ? 1.0 : 0.0) - n[i] * n[j]);
        T[i][j] = (i == j ? 1.0 : 0.0) - vfij;
        if (i == j) diagSq[i] = sqrt(fabs(vfij));
    }
}

// pressureInletOutletVelocity::evaluate at boundary face j
__device__ inline void piovEvaluate(const DM& m, const FV& F, long j)
{
    const int P = m.own[m.nI + j]; double T[3][3], dq[3]; piovT(m, m.nI + int(j), F.vf[j], T, dq);
    const double u0 = F.I(0, P), u1 = F.I(1, P), u2 = F.I(2, P);
    for (int c = 0; c < 3; ++c) F.b[c * F.nB + j] = 0.0 + (T[c][0] * u0 + T[c][1] * u1 + T[c][2] * u2);
}

// movingWallSlipVelocity value: n*(n & ref) + (I - nn) & U_P
__device__ inline double slipValue(const DM& m, const FV& F, int c, int j)
{
    const int f = m.nI + j, P = m.own[f];
    double nr = 0, nu = 0;
    for (int d = 0; d < 3; ++d) { nr += m.nf(d, f) * F.ref[d * F.nB + j]; nu += m.nf(d, f) * F.I(d, P); }
    return F.I(c, P) + m.nf(c, f) * (nr - nu);
}

// patch snGrad of component c at boundary face j (global face f = nI + j)
__device__ inline double bcSnGrad(const DM& m, const FV& F, int c, int j)
{
    const int f = m.nI + j, P = m.own[f]; const double dcf = m.dc[f];
    const int8_t k = F.kind[j];
    const double pif = F.I(c, P);
    if (fixedLike(k) || k == BC_CALC) return dcf * (F.B(c, j) - pif);
    if (k == BC_ZEROGRAD) return 0.0;
    if (k == BC_SLIPMOVE) return (slipValue(m, F, c, j) - pif) * dcf;
    if (k == BC_INLETOUTLET) { const double vfj = F.vf[j]; return (1 - vfj) * 0.0 + vfj * ((F.ref[c * F.nB + j] - pif) * dcf); }
    // PIOV: (T & pif - pif)*dc  (refValue = 0, refGrad = 0)
    double T[3][3], dq[3]; piovT(m, f, F.vf[j], T, dq);
    const double tv = T[c][0] * F.I(0, P) + T[c][1] * F.I(1, P) + T[c][2] * F.I(2, P);
    return (0.0 + tv - pif) * dcf;
}

// value coefficients (convection): valueInternalCoeffs / valueBoundaryCoeffs
__device__ inline void bcValueCoeffs(const DM& m, const FV& F, int c, int j, double& vic, double& vbc)
{
    const int8_t k = F.kind[j];
    if (fixedLike(k)) { vic = 0.0; vbc = F.B(c, j); return; }
    if (k == BC_ZEROGRAD) { vic = 1.0; vbc = 0.0; return; }
    if (k == BC_SLIPMOVE) { const int f = m.nI + j; vic = 1.0 - fabs(m.nf(c, f)); vbc = F.B(c, j) - vic * F.I(c, m.own[f]); return; }
    if (k == BC_INLETOUTLET) { const double vfj = F.vf[j]; vic = 1.0 * (1.0 - vfj); vbc = (1 - vfj) * 0.0 + vfj * F.ref[c * F.nB + j]; return; }
    if (k == BC_PIOV) {
        const int f = m.nI + j; double T[3][3], dq[3]; piovT(m, f, F.vf[j], T, dq);
        vic = 1.0 - dq[c]; vbc = F.B(c, j) - vic * F.I(c, m.own[f]); return;
    }
    vic = 0; vbc = 0;  // calculated: not used in matrices
}
// gradient coefficients (laplacian): gradientInternalCoeffs / gradientBoundaryCoeffs
__device__ inline void bcGradCoeffs(const DM& m, const FV& F, int c, int j, double& gic, double& gbc)
{
    const int f = m.nI + j; const double dcf = m.dc[f]; const int8_t k = F.kind[j];
    if (fixedLike(k)) { gic = -1.0 * dcf; gbc = dcf * F.B(c, j); return; }
    if (k == BC_ZEROGRAD) { gic = 0.0; gbc = 0.0; return; }
    if (k == BC_SLIPMOVE) { gic = -dcf * fabs(m.nf(c, f)); gbc = bcSnGrad(m, F, c, j) - gic * F.I(c, m.own[f]); return; }
    if (k == BC_INLETOUTLET) { const double vfj = F.vf[j]; gic = -1.0 * vfj * dcf; gbc = (1 - vfj) * 0.0 + vfj * (dcf * F.ref[c * F.nB + j]); return; }
    if (k == BC_PIOV) {
        double T[3][3], dq[3]; piovT(m, f, F.vf[j], T, dq);
        gic = -dcf * dq[c]; gbc = bcSnGrad(m, F, c, j) - gic * F.I(c, m.own[f]); return;
    }
    gic = 0; gbc = 0;
}

// ------------------------------------------------------------------ linear system (lduMatrix + fvMatrix boundary coeffs)
struct Matrix {
    int nComp = 1; bool asym = false;
    DArray<double> diag, upper, lower, source, ic, bc, ffc;  // ffc: faceFluxCorrection (internal faces), p only
    void alloc(int nc, const DM& m, bool asymmetric)
    {
        nComp = nc; asym = asymmetric;
        diag.alloc(m.nC); upper.alloc(m.nI); lower.alloc(asymmetric ? m.nI : 0);
        source.alloc(size_t(nc) * m.nC); ic.alloc(size_t(nc) * m.nB); bc.alloc(size_t(nc) * m.nB);
    }
    void zero() { diag.zero(); upper.zero(); if (asym) lower.zero(); source.zero(); ic.zero(); bc.zero(); if (ffc.n) ffc.zero(); }
    double* L() { return asym ? lower.p : upper.p; }
};

} // namespace gf
