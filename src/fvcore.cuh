// fvcore.cuh: device mesh, fields, boundary conditions and finite-volume operators.
// Every operator reproduces the OpenFOAM v2512 implementation named in its comment, including the
// floating-point expression forms (e.g. linear interpolation as w*(P - N) + N).
#pragma once
#include "gpu.cuh"
#include "mesh.hpp"

#include <cstdint>

namespace gf {

constexpr double SMALL = 1e-15;
constexpr double VSMALL = 1e-300;
constexpr double ROOTVSMALL = 1e-150;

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
    const double* cornerW;             // nB: 1/(wall faces of owner cell), wall faces only
    __device__ double sf(int d, int f) const { return Sf[d * nF + f]; }
    __device__ double cfc(int d, int f) const { return Cf[d * nF + f]; }
    __device__ double cc(int d, int c) const { return C[d * nC + c]; }
    __device__ double nf(int d, int f) const { return Sf[d * nF + f] / magSf[f]; }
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
    DArray<double> Sf, magSf, Cf, C, V, w, dc, ndc, cv, y, yB, nwy, cornerW;
    std::vector<int> wallFacesB;  // boundary indices of wall faces (host)
    DM view{};
    void upload(const Mesh& m)
    {
        own.upload(m.owner); nei.upload(m.neighbour); cfs.upload(m.cellFaceStart); cf.upload(m.cellFaces);
        rowStart.upload(m.rowStart); colIdx.upload(m.colIdx); nzFace.upload(m.nzFace); bPatch.upload(m.bfacePatch);
        nzUp.upload(m.nzUpper); zone.upload(m.zoneCell); mrfFace.upload(m.mrfFace);
        Sf.upload(m.Sf); magSf.upload(m.magSf); Cf.upload(m.Cf); C.upload(m.C); V.upload(m.V);
        w.upload(m.weights); dc.upload(m.deltaCoeffs); ndc.upload(m.nonOrthDeltaCoeffs); cv.upload(m.corrVec);
        y.upload(m.y); yB.upload(m.yB); nwy.upload(m.nearWallY);
        // omegaWallFunction cornerWeights: 1/(number of omegaWallFunction faces of the cell); all walls use it here
        std::vector<int> cnt(m.nCells, 0); std::vector<double> cw(m.nBFaces(), 0.0);
        for (auto& p : m.patches) if (p.kind == PatchKind::Wall) for (int i = 0; i < p.size; ++i) ++cnt[m.owner[p.start + i]];
        for (auto& p : m.patches) if (p.kind == PatchKind::Wall) for (int i = 0; i < p.size; ++i) { cw[p.bstart + i] = 1.0 / cnt[m.owner[p.start + i]]; wallFacesB.push_back(p.bstart + i); }
        cornerW.upload(cw);
        view = DM{m.nCells, m.nInternalFaces, m.nFaces, m.nBFaces(), own, nei, cfs, cf, rowStart, colIdx, nzFace, nzUp,
                  Sf, magSf, Cf, C, V, w, dc, ndc, cv, bPatch, zone, mrfFace, y, yB, nwy, cornerW};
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
// gradient scheme: base 0 = Gauss linear, 1 = leastSquares; limited = cellLimited <base> 1
struct GradSpec { int base = 0; bool limited = false; };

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
    double tv = T[0][c] * F.I(0, P) + T[1][c] * F.I(1, P) + T[2][c] * F.I(2, P);  // symm: T_ci = T_ic
    tv = T[c][0] * F.I(0, P) + T[c][1] * F.I(1, P) + T[c][2] * F.I(2, P);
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
