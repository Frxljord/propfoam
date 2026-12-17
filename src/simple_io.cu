// simple_io.cu: the case fields of Simple (reading, boundary conditions, restartable output) and the forces.
// See simple.cuh.
#include "simple.cuh"
#include "fvops.cuh"
#include "case_dict.hpp"
#include "field_layout.hpp"

#include <algorithm>
#include <filesystem>
#include <regex>

namespace gf {

// ===================================================================== reading
static int8_t bcKindFor(const std::string& field, const std::string& t)
{
    if (t == "fixedValue") return BC_FIXED;
    if (field == "U" && (t == "noSlip" || t == "movingWallVelocity" || t == "MRFnoSlip")) return BC_FIXED;
    if (t == "zeroGradient") return BC_ZEROGRAD;
    if (t == "inletOutlet") return BC_INLETOUTLET;
    if (t == "calculated") return BC_CALC;
    if (field == "U" && t == "pressureInletOutletVelocity") return BC_PIOV;
    if (field == "p" && t == "totalPressure") return BC_TOTALP;
    if (field == "k" && t == "kLowReWallFunction") return BC_KLOWRE;
    if (field == "omega" && t == "omegaWallFunction") return BC_OMEGAWF;
    if (field == "nut" && t == "nutLowReWallFunction") return BC_NUTLOWRE;
    if (field == "nut" && t == "nutUSpaldingWallFunction") return BC_NUTSPALDING;
    // at a wall with a given velocity the pressure flux is zero, so these reduce to zero gradient
    if (field == "p" && (t == "fixedFluxPressure" || t == "fixedFluxExtrapolatedPressure")) return BC_ZEROGRAD;
    throw std::runtime_error("unsupported boundary condition " + t + " for " + field);
}

void Simple::readFields(const std::string& dir, const std::string& initDir)
{
    auto path = [&](const std::string& name) {
        const bool init = !initDir.empty() && (name == "U" || name == "p" || name == "phi") && std::filesystem::exists(initDir + "/" + name);
        return (init ? initDir : dir) + "/" + name;
    };
    const int nC = m.nC, nB = m.nB;
    const std::vector<PatchInfo> pinfo = fieldPatches(hm);
    auto load = [&](Field& F, const std::string& name) {
        VolFieldData d = readVolField(path(name), nC, pinfo, F.nComp);
        bcDicts[name] = d.patches;
        const int nc = F.nComp;
        const std::vector<double> in = toComponentMajor(d.internal, nC, nc);
        std::vector<double> b(size_t(nc) * nB, 0.0), ref(size_t(nc) * nB, 0.0);
        std::vector<int8_t> kd(nB);
        for (auto& pp : hm.patches) {
            if (isNccPatch(pp.name)) {   // as OpenFOAM-13: U movingWallSlipVelocity, everything else zero gradient
                for (int i = 0; i < pp.size; ++i) {
                    const int j = pp.bstart + i; kd[j] = name == "U" ? BC_SLIPMOVE : BC_ZEROGRAD;
                    for (int c = 0; c < nc; ++c) b[size_t(c) * nB + j] = in[size_t(c) * nC + hm.owner[pp.start + i]];
                }
                continue;
            }
            const PatchFieldData& pf = d.patches.at(pp.name);
            const int8_t kind = bcKindFor(name, pf.type);
            std::vector<double> refv, val = pf.value;
            if (pf.type.rfind("fixedFlux", 0) == 0)
                for (int i = 0; i < pp.size; ++i) if (U.hkind[pp.bstart + i] != BC_FIXED) throw std::runtime_error(pf.type + " is supported only where U is fixed (" + pp.name + ")");
            if (pf.type == "MRFnoSlip")
                for (int i = 0; i < pp.size; ++i) if (hm.mrfFace[pp.start + i] != 1) throw std::runtime_error("MRFnoSlip: " + pp.name + " has faces outside the MRF zone");
            if (kind == BC_NUTSPALDING) {
                cfg.nutKappa = pf.dict.scalarOr("kappa", 0.41); cfg.nutE = pf.dict.scalarOr("E", 9.8);
                if (pf.dict.find("maxIter") || pf.dict.find("tolerance")) throw std::runtime_error("nutUSpaldingWallFunction: maxIter and tolerance are not supported");
            }
            if (kind == BC_INLETOUTLET) refv = fieldEntry(pf.dict.at("inletValue"), pp.size, nc);
            if (kind == BC_TOTALP) {
                refv = fieldEntry(pf.dict.at("p0"), pp.size, nc);
                if (pf.dict.wordOr("rho", "rho") != "rho" || pf.dict.wordOr("psi", "none") != "none") throw std::runtime_error("totalPressure: only kinematic (psi none) supported");
            }
            if (kind == BC_PIOV && pf.dict.find("tangentialVelocity")) throw std::runtime_error("pressureInletOutletVelocity tangentialVelocity not supported");
            if (kind == BC_OMEGAWF) {
                if (pf.dict.wordOr("blending", "binomial") != "binomial") throw std::runtime_error("omegaWallFunction: only binomial blending supported");
                cfg.blendN = pf.dict.scalarOr("n", 2.0); cfg.wfBeta1 = pf.dict.scalarOr("beta1", 0.075);
                cfg.Cmu = pf.dict.scalarOr("Cmu", 0.09); cfg.kappa = pf.dict.scalarOr("kappa", 0.41); cfg.E = pf.dict.scalarOr("E", 9.8);
                cfg.omegaBlended = switchOr(pf.dict, "blended", false);
            }
            for (int i = 0; i < pp.size; ++i) {
                const int j = pp.bstart + i; kd[j] = kind;
                for (int c = 0; c < nc; ++c) {
                    double v;
                    if (kind == BC_ZEROGRAD || kind == BC_OMEGAWF) v = in[size_t(c) * nC + hm.owner[pp.start + i]];  // evaluated / extrapolateInternal()
                    else if (!val.empty()) v = val[size_t(i) * nc + c];
                    else if (pf.type == "noSlip" || pf.type == "movingWallVelocity") v = 0;
                    else if (kind == BC_TOTALP) v = refv[size_t(i) * nc + c];
                    else throw std::runtime_error("no value for " + name + " on " + pp.name);
                    b[size_t(c) * nB + j] = v;
                    if (!refv.empty()) ref[size_t(c) * nB + j] = refv[size_t(i) * nc + c];
                }
            }
        }
        F.in.upload(in); F.b.upload(b); F.ref.upload(ref); F.kind.upload(kd); F.hkind = kd; F.vf.zero();
    };
    load(U, "U"); load(p, "p");
    if (cfg.salsa) load(nuTilda, "nuTilda"); else { load(k, "k"); load(omega, "omega"); }
    load(nut, "nut");
    if (cfg.salsa) {   // gamma = 1: unused
        std::vector<double> in(nC, 1.0), b(nB, 1.0); std::vector<int8_t> kd(nB, BC_ZEROGRAD);
        gam.in.upload(in); gam.b.upload(b); gam.kind.upload(kd); gam.hkind = kd;
    }
    else if (cfg.transition) load(gam, "gammaInt");
    else {   // gamma = 1 everywhere is plain kOmegaSST's k equation
        std::vector<double> in(nC, 1.0), b(nB, 1.0); std::vector<int8_t> kd(nB, BC_ZEROGRAD);
        gam.in.upload(in); gam.b.upload(b); gam.kind.upload(kd); gam.hkind = kd;
    }
    warnDecayControl();
    if (cfg.startRelabelled) relabel();
    // phi: read if present, else fvc::flux(U). With initDir, a phi of the start directory does not belong to U.
    const std::string phiFile = (initDir.empty() ? dir : initDir) + "/phi";
    if (!cfg.moving && std::filesystem::exists(phiFile)) {
        Dict d = parseDictFile(phiFile);
        std::vector<double> ph(m.nF, 0.0);
        const Periodic& per = hm.periodic;
        auto in = fieldEntry(d.at("internalField"), m.nI - long(per.pieces.size()), 1);
        for (long f = 0, k2 = 0; f < m.nI; ++f) if (!per.on || !per.face[f]) ph[f] = in[k2++];
        const Dict& bf = d.sub("boundaryField");
        if (per.on) {   // flux out of the first patch, shared by area among its coupled faces
            const auto va = fieldEntry(bf.sub(per.a.name).at("value"), per.a.size, 1);
            for (const auto& q : per.pieces) ph[q.face] = (q.aOwner ? 1.0 : -1.0) * va[q.ia] * (q.area / per.a.area[q.ia]);
        }
        for (auto& pp : hm.patches) {
            if (isNccPatch(pp.name)) continue;
            auto v = fieldEntry(bf.sub(pp.name).at("value"), pp.size, 1);
            std::copy(v.begin(), v.end(), ph.begin() + pp.start);
        }
        phi.upload(ph);
    } else {
        DM mm = m; const double* ui = U.in; const double* ub = U.b; double* ph = phi;
        forEach(m.nF, [=] __device__(long f) { ph[f] = faceFlux(mm, f, ui, ub); });
    }
}

// decayControl holds the free stream at (kInf, omegaInf) whatever the inflow carries: with other inletValues the flow
// relaxes to the ambient values within about 1/(beta omegaInf), and the case runs at the turbulence level of kInf
void Simple::warnDecayControl() const
{
    if (!cfg.decayControl) return;
    const auto check = [&](const Field& f, double inf, const char* name, const char* infName) {
        const auto ref = f.ref.download();
        for (const auto& pp : hm.patches) {
            if (isNccPatch(pp.name) || pp.size == 0 || f.hkind[pp.bstart] != BC_INLETOUTLET) continue;
            const double v = ref[pp.bstart];
            if (std::fabs(v - inf) <= 0.01 * std::fabs(inf)) continue;
            std::fprintf(stderr, "WARNING: decayControl: %s = %g but %s inletValue on %s is %g; the free stream will relax to %s, not to the inflow value\n",
                         infName, inf, name, pp.name.c_str(), v, infName);
            return;
        }
    };
    check(k, cfg.kInf, "k", "kInf"); check(omega, cfg.omegaInf, "omega", "omegaInf");
}

// ===================================================================== forces / output
// the patches of the case's forces function objects; without one, the walls that rotate (else every wall)
void Simple::selectForcePatches()
{
    forcePatchNames.clear();
    auto add = [&](const std::string& n) { if (std::find(forcePatchNames.begin(), forcePatchNames.end(), n) == forcePatchNames.end()) forcePatchNames.push_back(n); };
    if (!cfg.forcePatches.empty()) {
        for (const auto& pattern : cfg.forcePatches) {
            int found = 0;
            for (const auto& pp : hm.patches) {
                if (isNccPatch(pp.name)) continue;
                if (pp.name == pattern || std::regex_match(pp.name, std::regex(pattern))) { add(pp.name); ++found; }
            }
            if (!found) throw std::runtime_error("forces: no patch matches '" + pattern + "'");
        }
        return;
    }
    std::vector<std::string> walls;
    for (const auto& pp : hm.patches) {
        if (pp.kind != PatchKind::Wall || isNccPatch(pp.name) || !pp.size) continue;
        walls.push_back(pp.name);
        int rotating = 0;
        for (int i = 0; i < pp.size; ++i) rotating += !hm.zoneCell.empty() && hm.zoneCell[hm.owner[pp.start + i]];
        if (rotating == pp.size) add(pp.name);
    }
    if (forcePatchNames.empty()) forcePatchNames = walls;
}

void Simple::forces(double Fp[3], double Fv[3], double Mp[3], double Mv[3])
{
    if (forcePatchNames.empty()) throw std::runtime_error("no patches to integrate forces over");
    for (int i = 0; i < 3; ++i) Fp[i] = Fv[i] = Mp[i] = Mv[i] = 0;
    for (const auto& name : forcePatchNames) {
        const Patch& pp = hm.patches[hm.patchID(name)];
        if (pp.size) addPatchForces(pp, Fp, Fv, Mp, Mv);
    }
}

void Simple::addPatchForces(const Patch& pp, double Fp[3], double Fv[3], double Mp[3], double Mv[3])
{
    // Only the force patch is needed: gather its values on the device into one packed buffer (one copy, not one per
    // field and component). Per face: 9 gradU, p, nut, Sf (3), Cf (3).
    constexpr int STRIDE = 17;
    const int np = pp.size, bs = pp.bstart, nB = m.nB, nF = m.nF, nI = m.nI;
    static DArray<double> pack;
    pack.alloc(size_t(np) * STRIDE);
    // boundary gradient values (grad(U) scheme); they need the gradient in the cells at the patch only
    for (int c = 0; c < 3; ++c) gradComponent(m, view(U, m), c, U.gs, lsP, lsN, wk1, fTmp3, c, 3, dmesh.own.p + nI + bs, np);
    const double *gbp = fTmp3.p, *pbp = p.b.p, *nbp = nut.b.p, *sfp = dmesh.Sf.p, *cfp = dmesh.Cf.p;
    double* out = pack.p;
    forEach(np, [=] __device__(long i) {
        const long j = bs + i;
        double* o = out + i * STRIDE;
        loadTensor(gbp, nB, j, o);
        o[9] = pbp[j]; o[10] = nbp[j];
        for (int c = 0; c < 3; ++c) { const size_t first = size_t(c) * nF + nI + j; o[11 + c] = sfp[first]; o[14 + c] = cfp[first]; }
    });
    std::vector<double> h(size_t(np) * STRIDE);
    CK(cudaMemcpy(h.data(), pack.p, sizeof(double) * h.size(), cudaMemcpyDeviceToHost));
    const double rho = cfg.rhoInf;
    for (int i = 0; i < pp.size; ++i) {
        const double* e = h.data() + size_t(i) * STRIDE;
        const V3 Sf = {e[11], e[12], e[13]}, r = sub({e[14], e[15], e[16]}, cfg.CofR);
        const double* t = e;                          // gradU
        const double nuE = e[10] + cfg.nu, tr = t[0] + t[4] + t[8];
        double R_[9];  // devRhoReff = -rho*nuEff*dev(twoSymm(gradU))
        for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) R_[3 * a + b] = -rho * nuE * ((t[3 * a + b] + t[3 * b + a]) - (a == b ? (2.0 / 3.0) * tr : 0.0));
        V3 fN, fT;
        for (int d = 0; d < 3; ++d) { fN[d] = rho * Sf[d] * e[9]; fT[d] = Sf[0] * R_[d] + Sf[1] * R_[3 + d] + Sf[2] * R_[6 + d]; }
        const V3 mN = cross(r, fN), mT = cross(r, fT);
        for (int d = 0; d < 3; ++d) { Fp[d] += fN[d]; Fv[d] += fT[d]; Mp[d] += mN[d]; Mv[d] += mT[d]; }
    }
}

// eigenvalues of a symmetric 3x3 matrix a[9]: the middle one
__device__ static inline double middleEigenvalue(const double* a)
{
    const double p1 = a[1] * a[1] + a[2] * a[2] + a[5] * a[5];
    const double q = (a[0] + a[4] + a[8]) / 3.0;
    if (p1 < 1e-300) {   // diagonal
        const double lo = fmin(a[0], fmin(a[4], a[8])), hi = fmax(a[0], fmax(a[4], a[8]));
        return 3.0 * q - lo - hi;
    }
    const double p2 = (a[0] - q) * (a[0] - q) + (a[4] - q) * (a[4] - q) + (a[8] - q) * (a[8] - q) + 2.0 * p1, p = sqrt(p2 / 6.0);
    const double b00 = (a[0] - q) / p, b11 = (a[4] - q) / p, b22 = (a[8] - q) / p, b01 = a[1] / p, b02 = a[2] / p, b12 = a[5] / p;
    const double det = b00 * (b11 * b22 - b12 * b12) - b01 * (b01 * b22 - b12 * b02) + b02 * (b01 * b12 - b11 * b02);
    const double r = fmin(1.0, fmax(-1.0, det / 2.0)), phi = acos(r) / 3.0;
    const double e1 = q + 2.0 * p * cos(phi), e3 = q + 2.0 * p * cos(phi + 2.0943951023931953);
    return 3.0 * q - e1 - e3;
}
// Q = 1/2 (tr(g)^2 - tr(g & g)) and lambda2 (middle eigenvalue of symm(g)^2 + skew(g)^2) of the velocity gradient g[9]
__device__ static inline void vortexCriteria(const double* g, double& Q, double& lambda2)
{
    double S[9], W[9], A[9];
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) { S[3 * i + j] = 0.5 * (g[3 * i + j] + g[3 * j + i]); W[3 * i + j] = 0.5 * (g[3 * i + j] - g[3 * j + i]); }
    double trg = g[0] + g[4] + g[8], trgg = 0;
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
        trgg += g[3 * i + j] * g[3 * j + i];
        double a = 0; for (int k = 0; k < 3; ++k) a += S[3 * i + k] * S[3 * k + j] + W[3 * i + k] * W[3 * k + j];
        A[3 * i + j] = a;
    }
    Q = 0.5 * (trg * trg - trgg);
    lambda2 = middleEigenvalue(A);
}

// yPlus, wallShearStress, Q, lambda2 from the current solution, in derivedTmp (device numbering). OpenFOAM-13 function objects:
//  wallShearStress: -devTau on the wall patches, devTau = -nuEff (n & dev2(T(grad U)) + snGrad(U)) with the boundary
//                   gradient of grad(U) per gradSchemes, snGrad(U) = deltaCoeffs (U_wall - U_cell); kinematic
//  yPlus:           nutWallFunction patches: nutw.yPlus() -- nutLowRe: y sqrt(nu |snGrad U|) / nu, nutUSpalding: y uTau / nu;
//                   other walls: y sqrt(nuEff |snGrad U|) / nu; y is the nearWallDist (Mesh::nearWallY)
//  skinFrictionSign: +1 where the friction on the wall (-wallShearStress) points along the surface towards the trailing edge, -1 against
//                   it (reversed flow), 0 off the walls. The direction towards the trailing edge, projected onto the surface tangent
//                   plane, is the first of: skinDir (gfrun --skin-dir X Y Z); against the blade motion, -Omega x (xFace - origin),
//                   in a rotating case (MRF or moving mesh); xTE - xFace, xTE the wall face centre furthest along the forceCoeffs
//                   dragDir. With none of the three the field is not written
//  Q:               1/2 (tr(g)^2 - tr(g & g)) of grad(U), boundary values from the boundary gradient
// lambda2 (middle eigenvalue of symm(g)^2 + skew(g)^2) is not an OpenFOAM function object here. All are zero off the walls
// (Q, lambda2 excepted).
void Simple::computeDerived()
{
    derivedTmp.clear();
    if (derivedFields.empty()) return;
    const auto want = [&](const char* n) { for (auto& d : derivedFields) if (d == n || d == "all") return true; return false; };
    for (auto& d : derivedFields) if (d != "all" && d != "yPlus" && d != "wallShearStress" && d != "skinFrictionSign" && d != "Q" && d != "lambda2")
        throw std::runtime_error("unknown derived field '" + d + "' (yPlus, wallShearStress, skinFrictionSign, Q, lambda2, all)");
    const int nC = m.nC, nB = m.nB, nF = m.nF, nI = m.nI;
    gradField(U, wk1, fTmp3);
    const double *gi = wk1, *gb = fTmp3, *nb = nut.b, *ui = U.in, *ub = U.b, *sfp = dmesh.Sf.p, *msf = dmesh.magSf.p, *dcp = dmesh.dc.p, *ywall = dmesh.nwy.p;
    const int* own = dmesh.own.p; const int8_t* nk = nut.kind;
    const double nu = cfg.nu, kap = cfg.nutKappa, E = cfg.nutE;
    if (want("wallShearStress") || want("yPlus") || want("skinFrictionSign")) {
        Field& w = derivedTmp["wallShearStress"]; w.alloc(3, nC, nB);
        Field& yp = derivedTmp["yPlus"]; yp.alloc(1, nC, nB);
        double *wb = w.b, *yb = yp.b;
        const std::array<double, 3> Om = cfg.Omega, org = cfg.origin;
        const bool rotating = Om[0] != 0 || Om[1] != 0 || Om[2] != 0;
        bool wantSign = want("skinFrictionSign");
        if (wantSign && !hasSkinDir && !rotating && !cfg.hasDragDir) {
            std::fprintf(stderr, "WARNING: skinFrictionSign not written: the trailing edge direction is unknown (no rotation and no forceCoeffs dragDir); pass --skin-dir X Y Z\n");
            wantSign = false;
        }
        Field& sg = derivedTmp["skinFrictionSign"]; sg.alloc(1, nC, nB);
        double *sb = sg.b; const double* cfp = dmesh.Cf.p;
        double xTE[3] = {0, 0, 0};
        if (wantSign && !hasSkinDir && !rotating) {   // trailing edge: the wall face centre furthest along the flow direction
            const auto cf = dmesh.Cf.download(); const auto yw = dmesh.nwy.download();
            const auto& dd = cfg.dragDir; double best = -1e300;
            for (int j = 0; j < nB; ++j) {
                if (!(yw[j] > 0)) continue;
                const long f = nI + j; const double s = cf[f] * dd[0] + cf[nF + f] * dd[1] + cf[2 * nF + f] * dd[2];
                if (s > best) { best = s; for (int d = 0; d < 3; ++d) xTE[d] = cf[d * nF + f]; }
            }
        }
        const double te0 = xTE[0], te1 = xTE[1], te2 = xTE[2];
        const bool useDir = hasSkinDir, useRot = !hasSkinDir && rotating;
        const double sd0 = skinDir[0], sd1 = skinDir[1], sd2 = skinDir[2];
        const double w0 = Om[0], w1 = Om[1], w2 = Om[2], o0 = org[0], o1 = org[1], o2 = org[2];
        forEach(nB, [=] __device__(long j) {
            const double y = ywall[j];
            if (!(y > 0)) return;
            const long f = nI + j; const int P = own[f];
            double t[9]; loadTensor(gb, nB, j, t);
            const double tr = t[0] + t[4] + t[8], nuEff = nb[j] + nu;
            const double n[3] = {sfp[f] / msf[f], sfp[nF + f] / msf[f], sfp[2 * nF + f] / msf[f]};
            double sn[3], magSn = 0, magUp = 0;
            for (int d = 0; d < 3; ++d) {
                const double up = ub[d * nB + j] - ui[d * nC + P];
                sn[d] = dcp[f] * up; magSn += sn[d] * sn[d]; magUp += up * up;
            }
            magSn = sqrt(magSn); magUp = sqrt(magUp);
            for (int d = 0; d < 3; ++d) {
                // n & dev2(T(gradU)) : sum_i n_i (gradU_di - 2/3 tr(gradU) delta_di) with gradU_ab = d_a U_b
                double a = 0;
                for (int i = 0; i < 3; ++i) a += n[i] * (t[3 * d + i] - (i == d ? (2.0 / 3.0) * tr : 0.0));
                wb[d * nB + j] = nuEff * (a + sn[d]);
            }
            if (wantSign) {
                double dv[3] = {te0 - cfp[f], te1 - cfp[nF + f], te2 - cfp[2 * nF + f]};
                if (useDir) { dv[0] = sd0; dv[1] = sd1; dv[2] = sd2; }
                else if (useRot) {
                    const double r0 = cfp[f] - o0, r1 = cfp[nF + f] - o1, r2 = cfp[2 * nF + f] - o2;
                    dv[0] = w2 * r1 - w1 * r2; dv[1] = w0 * r2 - w2 * r0; dv[2] = w1 * r0 - w0 * r1;
                }
                const double dn = dv[0] * n[0] + dv[1] * n[1] + dv[2] * n[2];
                double tw = 0, tl = 0;
                for (int d = 0; d < 3; ++d) { dv[d] -= dn * n[d]; tl += dv[d] * dv[d]; tw += wb[d * nB + j] * dv[d]; }
                tw = -tw;   // the friction on the wall; wallShearStress is the stress on the fluid
                sb[j] = tl > 0 ? (tw > 0 ? 1.0 : tw < 0 ? -1.0 : 0.0) : 0.0;
            }
            if (nk[j] == BC_NUTLOWRE) yb[j] = y * sqrt(nu * magSn) / nu;
            else if (nk[j] == BC_NUTSPALDING) yb[j] = y * spaldingUTau(nb[j], nu, y, magUp, magSn, kap, E) / nu;
            else yb[j] = y * sqrt(nuEff * magSn) / nu;
        });
        if (!want("wallShearStress")) derivedTmp.erase("wallShearStress");
        if (!want("yPlus")) derivedTmp.erase("yPlus");
        if (!wantSign) derivedTmp.erase("skinFrictionSign");
    }
    if (want("Q") || want("lambda2")) {
        Field& q = derivedTmp["Q"]; q.alloc(1, nC, nB);
        Field& l2 = derivedTmp["lambda2"]; l2.alloc(1, nC, nB);
        double *qi = q.in, *qb = q.b, *li = l2.in, *lb = l2.b;
        forEach(nC, [=] __device__(long c) { double t[9]; loadTensor(gi, nC, c, t); vortexCriteria(t, qi[c], li[c]); });
        forEach(nB, [=] __device__(long j) { double t[9]; loadTensor(gb, nB, j, t); vortexCriteria(t, qb[j], lb[j]); });
        if (!want("Q")) derivedTmp.erase("Q");
        if (!want("lambda2")) derivedTmp.erase("lambda2");
    }
    CK(cudaDeviceSynchronize());
}

void Simple::write(const std::string& dir)
{
    std::filesystem::create_directories(dir);
    if (cfg.mrf) mrfCorrectBoundaryVelocity();   // the wall velocity the solver sees: a no-op after a run, matters when re-writing stored fields
    computeDerived();   // before relabelling: the gradient operators follow the current device numbering
    // output in the numbering of the case mesh
    const bool swap = sliding && sliding->relabelled(position);
    if (swap) relabel();
    const std::vector<PatchInfo> pinfo = fieldPatches(hm);
    const Periodic& per = hm.periodic;
    auto periodicValues = [&](const std::vector<double>& iv, int nc, std::vector<std::vector<double>>& pv) { periodicPatchValues(hm, iv, nc, pv); };
    auto out = [&](Field& F, const char* name, const char* cls, const char* dims) {
        auto in = F.in.download(), b = F.b.download(); const int nc = F.nComp, nC = m.nC, nB = m.nB;
        const std::vector<double> iv = toTuples(in, nC, 0, nC, nc);
        std::vector<std::vector<double>> pv;
        for (auto& pp : hm.patches) if (!isNccPatch(pp.name)) pv.push_back(toTuples(b, nB, pp.bstart, pp.size, nc));
        periodicValues(iv, nc, pv);
        writeVolField(dir + "/" + name, name, cls, dims, nc, iv, pinfo, pv, bcDicts.count(name) ? &bcDicts.at(name) : nullptr);
    };
    out(U, "U", "volVectorField", "[0 1 -1 0 0 0 0]"); out(p, "p", "volScalarField", "[0 2 -2 0 0 0 0]");
    if (cfg.salsa) out(nuTilda, "nuTilda", "volScalarField", "[0 2 -1 0 0 0 0]");
    else { out(k, "k", "volScalarField", "[0 2 -2 0 0 0 0]"); out(omega, "omega", "volScalarField", "[0 0 -1 0 0 0 0]"); }
    out(nut, "nut", "volScalarField", "[0 2 -1 0 0 0 0]"); if (cfg.transition) out(gam, "gammaInt", "volScalarField", "[0 0 0 0 0 0 0]");
    for (auto& [name, f] : derivedTmp)
        out(f, name.c_str(), name == "wallShearStress" ? "volVectorField" : "volScalarField",
            name == "wallShearStress" ? "[0 2 -2 0 0 0 0]" : name == "yPlus" || name == "skinFrictionSign" ? "[0 0 0 0 0 0 0]" : "[0 0 -2 0 0 0 0]");
    derivedTmp.clear();
    if (cfg.iddes) {   // diagnostics (not read back): RANS weight (zero until the first step) and filter width
        // boundary faces are last in hm.owner; on a moving mesh pp.start follows the device numbering, hm.owner does not
        auto diag = [&](DArray<double>& a, const char* name, const char* dims) {
            const auto v = a.download();
            std::vector<std::vector<double>> pv;
            for (auto& pp : hm.patches) { if (isNccPatch(pp.name)) continue; std::vector<double> b(pp.size); for (int i = 0; i < pp.size; ++i) b[i] = v[hm.owner[hm.owner.size() - m.nB + pp.bstart + i]]; pv.push_back(b); }
            periodicValues(v, 1, pv);
            writeVolField(dir + "/" + name, name, "volScalarField", dims, 1, v, pinfo, pv);
        };
        diag(fdTilda, "fdTilda", "[0 0 0 0 0 0 0]"); diag(delta, "IDDESDelta", "[0 1 0 0 0 0 0]");
    }
    // phi, as OpenFOAM writes it: restart continues from the conservative flux field.
    // Not written for a moving mesh (its coupled faces exist only at this instant).
    if (!cfg.moving) {
        const auto ph = phi.download();
        std::vector<double> in;
        for (int f = 0; f < m.nI; ++f) if (!per.on || !per.face[f]) in.push_back(ph[f]);
        std::vector<std::vector<double>> pv;
        for (auto& pp : hm.patches) if (!isNccPatch(pp.name)) pv.emplace_back(ph.begin() + pp.start, ph.begin() + pp.start + pp.size);
        if (per.on) {   // each patch's flux out of its own cells
            std::vector<double> va(per.a.size, 0.0), vb(per.b.size, 0.0);
            for (const auto& q : per.pieces) { const double out_a = q.aOwner ? ph[q.face] : -ph[q.face]; va[q.ia] += out_a; vb[q.ib] -= out_a; }
            pv.push_back(std::move(va)); pv.push_back(std::move(vb));
        }
        writeVolField(dir + "/phi", "phi", "surfaceScalarField", "[0 3 -1 0 0 0 0]", 1, in, pinfo, pv);
    }
    if (swap) relabel();
}

} // namespace gf
