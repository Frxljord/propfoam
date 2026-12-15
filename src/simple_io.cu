// simple_io.cu: the case fields of Simple (reading, boundary conditions, restartable output) and the forces.
// See simple.cuh.
#include "simple.cuh"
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

void Simple::readFields(const std::string& dir)
{
    const int nC = m.nC, nB = m.nB;
    const std::vector<PatchInfo> pinfo = fieldPatches(hm);
    auto load = [&](Field& F, const std::string& name) {
        VolFieldData d = readVolField(dir + "/" + name, nC, pinfo, F.nComp);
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
    load(U, "U"); load(p, "p"); load(k, "k"); load(omega, "omega"); load(nut, "nut");
    if (cfg.transition) load(gam, "gammaInt");
    else {   // gamma = 1 everywhere is plain kOmegaSST's k equation
        std::vector<double> in(nC, 1.0), b(nB, 1.0); std::vector<int8_t> kd(nB, BC_ZEROGRAD);
        gam.in.upload(in); gam.b.upload(b); gam.kind.upload(kd); gam.hkind = kd;
    }
    if (cfg.startRelabelled) relabel();
    // phi: read if present, else fvc::flux(U)
    if (!cfg.moving && std::filesystem::exists(dir + "/phi")) {
        Dict d = parseDictFile(dir + "/phi");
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
    gradField(U, wk1, fTmp3);  // boundary gradient values (grad(U) scheme)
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

void Simple::write(const std::string& dir)
{
    std::filesystem::create_directories(dir);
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
    out(k, "k", "volScalarField", "[0 2 -2 0 0 0 0]"); out(omega, "omega", "volScalarField", "[0 0 -1 0 0 0 0]");
    out(nut, "nut", "volScalarField", "[0 2 -1 0 0 0 0]"); if (cfg.transition) out(gam, "gammaInt", "volScalarField", "[0 0 0 0 0 0 0]");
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
