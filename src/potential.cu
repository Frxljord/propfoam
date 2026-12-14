// potential.cu: GPU twin of potentialFoam (v2512) + MRF. See potential.cuh.
// The sequence follows potentialFoam.C / createFields.H, adjustPhi.C, MRFZone(Templates).C and fvcReconstruct.C.
#include "potential.cuh"
#include "fvops.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <regex>

namespace gf {

// ===================================================================== dictionaries
static std::string joined(const Entry* e)
{
    if (!e) return "";
    std::string s;
    for (auto& t : e->tokens) { if (!s.empty()) s += ' '; s += t.s; }
    return s;
}
static bool isOn(const std::string& w) { return w == "yes" || w == "on" || w == "true" || w == "1"; }

// schemes/<sub>/<key>, else schemes/<sub>/default
static std::string scheme(const Dict& schemes, const char* sub, const std::string& key)
{
    const Dict& d = schemes.sub(sub);
    const Entry* e = d.find(key);
    if (!e) e = d.find("default");
    const std::string s = joined(e);
    if (s.empty() || s == "none") throw std::runtime_error(std::string("no ") + sub + " entry for " + key);
    return s;
}

static GradSpec gradScheme(const std::string& w)
{
    GradSpec g; std::string t = w;
    if (t.rfind("cellLimited ", 0) == 0) {
        g.limited = true; t = t.substr(12);
        if (t.size() < 2 || t.compare(t.size() - 2, 2, " 1") != 0) throw std::runtime_error("unsupported grad scheme '" + w + "' (cellLimited needs coefficient 1)");
        t.resize(t.size() - 2);
    }
    if (t == "Gauss linear") g.base = 0; else if (t == "leastSquares") g.base = 1;
    else throw std::runtime_error("unsupported grad scheme '" + w + "' (supported: Gauss linear, leastSquares, optionally cellLimited <scheme> 1)");
    return g;
}

// "Gauss linear <snGrad>" -> limiter coefficient (< 0: unlimited corrected, 0: uncorrected)
static double laplacianLimit(const std::string& w)
{
    if (w.rfind("Gauss linear ", 0) != 0) throw std::runtime_error("unsupported laplacian scheme '" + w + "'");
    const std::string s = w.substr(13);
    if (s == "corrected") return -1.0;
    if (s == "uncorrected") return 0.0;
    std::string num;
    if (s.rfind("limited corrected ", 0) == 0) num = s.substr(18);
    else if (s.rfind("limited ", 0) == 0) num = s.substr(8);
    else throw std::runtime_error("unsupported snGrad scheme '" + s + "' (supported: corrected, uncorrected, limited corrected X, limited X)");
    size_t used = 0; const double x = std::stod(num, &used);
    if (used != num.size() || !(x >= 0 && x <= 1)) throw std::runtime_error("limit coefficient must be in [0,1]: '" + w + "'");
    return x;
}

static SolverCtl solverCtl(const Dict& d)
{
    auto sw = [&](const char* k, bool def) { return d.find(k) ? isOn(d.word(k)) : def; };
    auto in = [&](const char* k, int def) { return int(d.scalarOr(k, def)); };
    SolverCtl c;
    c.name = d.word("solver");
    c.tol = d.scalarOr("tolerance", 1e-6); c.relTol = d.scalarOr("relTol", 0);
    c.maxIter = in("maxIter", 1000); c.minIter = in("minIter", 0); c.nSweeps = in("nSweeps", 1);
    c.smoother = d.wordOr("smoother", c.smoother);
    c.chebyDegree = in("chebyDegree", 3); c.chebyRatio = d.scalarOr("chebyRatio", 20);
    if (d.find("preconditioner")) {
        const Entry& pe = d.at("preconditioner");
        c.preconditioner = pe.isDict() ? pe.dict->word("preconditioner") : d.word("preconditioner");
    }
    c.nCellsInCoarsestLevel = in("nCellsInCoarsestLevel", 10); c.mergeLevels = in("mergeLevels", 1);
    c.nPreSweeps = in("nPreSweeps", 0); c.nPostSweeps = in("nPostSweeps", 2); c.nFinestSweeps = in("nFinestSweeps", 2);
    c.postSweepsLevelMultiplier = in("postSweepsLevelMultiplier", 1); c.maxPostSweeps = in("maxPostSweeps", 4);
    c.cacheAgglomeration = sw("cacheAgglomeration", true); c.interpolateCorrection = sw("interpolateCorrection", false);
    c.scaleCorrection = sw("scaleCorrection", true); c.directSolveCoarsest = sw("directSolveCoarsest", false);
    c.agglomerator = d.wordOr("agglomerator", "faceAreaPair");
    return c;
}

// MRFZoneList (constant/MRFProperties): every active zone, with its MRFZone::setMRFFaces classification
static std::vector<MrfZone> readMrf(const Mesh& m, const std::string& caseDir)
{
    std::vector<MrfZone> out;
    const std::string path = caseDir + "/constant/MRFProperties";
    if (!std::filesystem::exists(path)) return out;
    const Dict d = parseDictFile(path);
    std::map<std::string, std::vector<int32_t>> cellZones;
    for (auto& [name, e] : d.entries) {
        if (!e.isDict()) continue;
        const Dict& z = *e.dict;
        if (z.find("active") && !isOn(z.word("active"))) continue;
        if (cellZones.empty()) cellZones = readCellZones(caseDir + "/constant/polyMesh/cellZones");
        MrfZone Z; Z.name = name;
        const auto it = cellZones.find(z.word("cellZone"));
        if (it == cellZones.end()) throw std::runtime_error("MRF " + name + ": cellZone " + z.word("cellZone") + " not found");
        const auto ax = z.vec("axis"); const double ma = std::sqrt(ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]);
        const std::string om = joined(&z.at("omega"));
        const auto& tok = z.at("omega").tokens;
        if (!(tok.size() == 1 && tok[0].kind == Token::NUMBER) && !(tok.size() == 2 && tok[0].s == "constant"))
            throw std::runtime_error("MRF " + name + ": omega must be a constant, got '" + om + "'");
        const double omega = tok.back().num;
        for (int i = 0; i < 3; ++i) Z.Omega[i] = omega * (ax[i] / ma);
        Z.origin = z.vec("origin");
        // nonRotatingPatches: words or "regular expressions"
        std::vector<char> excluded(m.patches.size(), 0);
        if (const Entry* nr = z.find("nonRotatingPatches"))
            for (auto& t : nr->tokens) {
                if (t.kind != Token::WORD && t.kind != Token::STRING) continue;
                if (t.s.rfind("List<", 0) == 0) continue;
                for (size_t i = 0; i < m.patches.size(); ++i)
                    if (t.kind == Token::STRING ? std::regex_match(m.patches[i].name, std::regex(t.s)) : m.patches[i].name == t.s) excluded[i] = 1;
            }
        std::vector<char> zoneCell(m.nCells, 0);
        for (int c : it->second) zoneCell[c] = 1;
        Z.face.assign(m.nFaces, 0);
        for (int f = 0; f < m.nInternalFaces; ++f) if (zoneCell[m.owner[f]] || zoneCell[m.neighbour[f]]) Z.face[f] = 1;
        for (size_t i = 0; i < m.patches.size(); ++i) {
            const Patch& pp = m.patches[i];
            for (int f = pp.start; f < pp.start + pp.size; ++f) if (zoneCell[m.owner[f]]) Z.face[f] = excluded[i] ? 2 : 1;
        }
        out.push_back(std::move(Z));
    }
    return out;
}

void PotentialFlow::readDictionaries(const std::string& caseDir)
{
    const Dict schemes = parseDictFile(caseDir + "/system/fvSchemes");
    phiLimit = laplacianLimit(scheme(schemes, "laplacianSchemes", "laplacian(1,Phi)"));
    gradPhi = gradScheme(scheme(schemes, "gradSchemes", "grad(Phi)"));
    if (opt.writep) {
        const std::string name = opt.pName;
        pLimit = laplacianLimit(scheme(schemes, "laplacianSchemes", "laplacian(" + name + ")"));
        gradP = gradScheme(scheme(schemes, "gradSchemes", "grad(" + name + ")"));
        std::string s = scheme(schemes, "divSchemes", "div(phi,U)");
        boundedU = s.rfind("bounded ", 0) == 0;
        if (boundedU) s = s.substr(8);
        if (s.rfind("Gauss linearUpwind ", 0) == 0) { conv = Conv::LinearUpwind; gradU = gradScheme(scheme(schemes, "gradSchemes", s.substr(19))); }
        else if (s.rfind("Gauss LUST ", 0) == 0) { conv = Conv::LUST; gradU = gradScheme(scheme(schemes, "gradSchemes", s.substr(11))); }
        else if (s == "Gauss upwind") conv = Conv::Upwind;
        else if (s == "Gauss linear") conv = Conv::Linear;
        else throw std::runtime_error("unsupported div(phi,U) scheme for -writep: '" + s + "' (supported: Gauss linearUpwind <grad>, LUST <grad>, upwind, linear)");
        if (scheme(schemes, "divSchemes", "div(div(phi,U))") != "Gauss linear") throw std::runtime_error("div(div(phi,U)) must be Gauss linear");
    }

    const Dict sol = parseDictFile(caseDir + "/system/fvSolution");
    const Dict& solvers = sol.sub("solvers");
    auto entry = [&](const std::string& field) -> const Dict* {
        const Entry* e = solvers.find(field);
        return e && e->isDict() ? e->dict.get() : nullptr;
    };
    const Dict* dp = entry(opt.pName);
    if (const Dict* d = entry("Phi")) solPhi = solverCtl(*d);
    else if (dp) {
        solPhi = solverCtl(*dp); solPhi.relTol = 0;
        std::printf("note: no solvers/Phi entry in fvSolution (potentialFoam would stop); using the %s entry with relTol 0\n", opt.pName.c_str());
    } else throw std::runtime_error("no solvers/Phi entry in fvSolution");
    if (opt.writep) {
        if (!dp) throw std::runtime_error("no solvers/" + opt.pName + " entry in fvSolution");
        solP = solverCtl(*dp);
    }
    if (const Entry* e = sol.find("potentialFlow"); e && e->isDict()) nNonOrth = int(e->dict->scalarOr("nNonOrthogonalCorrectors", 0));
}

// findRefCell (setRefCell): <name>RefCell or <name>RefPoint, and <name>RefValue, of the potentialFlow dictionary.
// RefPoint takes the cell with the nearest centre.
static void refCell(const Mesh& m, const std::string& caseDir, const std::string& name, long& cell, double& value)
{
    const Dict sol = parseDictFile(caseDir + "/system/fvSolution");
    const Entry* e = sol.find("potentialFlow");
    const Dict* d = e && e->isDict() ? e->dict.get() : nullptr;
    if (d && d->find(name + "RefCell")) cell = long(d->scalar(name + "RefCell"));
    else if (d && d->find(name + "RefPoint")) {
        const auto x = d->vec(name + "RefPoint");
        double best = 1e300;
        for (int c = 0; c < m.nCells; ++c) {
            double r = 0; for (int q = 0; q < 3; ++q) { const double t = m.C[size_t(q) * m.nCells + c] - x[q]; r += t * t; }
            if (r < best) { best = r; cell = c; }
        }
    } else throw std::runtime_error("Unable to set reference cell for field " + name + ": supply potentialFlow/" + name + "RefCell or " + name + "RefPoint in fvSolution");
    if (cell < 0 || cell >= m.nCells) throw std::runtime_error("illegal " + name + "RefCell");
    value = d->scalar(name + "RefValue");
}

// ===================================================================== fields
static Entry wordEntry(const std::string& w)
{
    Entry e; Token t; t.kind = Token::WORD; t.s = w; e.tokens.push_back(t); return e;
}
static PatchFieldData builtPatch(const std::string& type)
{
    PatchFieldData d; d.type = type; d.dict.entries.push_back({"type", wordEntry(type)});
    if (type == "fixedValue") {
        Entry v = wordEntry("uniform"); Token t; t.kind = Token::NUMBER; t.s = "0"; v.tokens.push_back(t);
        d.dict.entries.push_back({"value", v});
    }
    return d;
}

void PotentialFlow::readFields(const std::string& dir)
{
    const int nC = m.nC, nB = m.nB;
    std::vector<PatchInfo> pinfo;
    for (auto& pp : hm.patches) pinfo.push_back(PatchInfo{pp.name, pp.kind == PatchKind::Wall ? "wall" : "patch", pp.size, pp.start});

    // ---- U: internal field and every assignable patch value are zeroed (createFields.H); fixed and mixed
    // patches keep the value of the file
    VolFieldData u = readVolField(dir + "/U", nC, pinfo, 3);
    bcDicts["U"] = u.patches;
    std::vector<double> ub(3 * size_t(nB), 0.0), uref(3 * size_t(nB), 0.0);
    std::vector<int8_t> uk(nB);
    std::vector<char> uFixes(hm.patches.size(), 0);
    for (size_t ip = 0; ip < hm.patches.size(); ++ip) {
        const Patch& pp = hm.patches[ip];
        const PatchFieldData& pf = u.patches.at(pp.name);
        const std::string& t = pf.type;
        int8_t kind;
        if (t == "fixedValue" || t == "noSlip" || t == "movingWallVelocity") kind = BC_FIXED;
        else if (t == "zeroGradient") kind = BC_ZEROGRAD;
        else if (t == "inletOutlet") kind = BC_INLETOUTLET;
        else if (t == "pressureInletOutletVelocity") kind = BC_PIOV;
        else if (t == "calculated") kind = BC_CALC;
        else throw std::runtime_error("unsupported boundary condition " + t + " for U on " + pp.name);
        if (kind == BC_PIOV && pf.dict.find("tangentialVelocity")) throw std::runtime_error("pressureInletOutletVelocity tangentialVelocity not supported");
        const bool keeps = kind == BC_FIXED || kind == BC_INLETOUTLET || kind == BC_PIOV;
        uFixes[ip] = keeps;
        std::vector<double> ref;
        if (kind == BC_INLETOUTLET) ref = fieldEntry(pf.dict.at("inletValue"), pp.size, 3);
        if (keeps && t != "noSlip" && pf.value.empty() && !(t == "movingWallVelocity")) throw std::runtime_error("no value for U on " + pp.name);
        for (int i = 0; i < pp.size; ++i) {
            const int j = pp.bstart + i; uk[j] = kind;
            for (int c = 0; c < 3; ++c) {
                if (keeps && t != "noSlip" && !pf.value.empty()) ub[size_t(c) * nB + j] = pf.value[size_t(i) * 3 + c];
                if (!ref.empty()) uref[size_t(c) * nB + j] = ref[size_t(i) * 3 + c];
            }
        }
    }
    U.alloc(3, nC, nB); U.b.upload(ub); U.ref.upload(uref); U.kind.upload(uk); U.hkind = uk;

    // ---- p: read if present, else zeroGradient where U fixes the value and fixedValue 0 elsewhere
    const bool haveP = std::filesystem::exists(dir + "/" + opt.pName);
    VolFieldData pd;
    if (haveP) pd = readVolField(dir + "/" + opt.pName, nC, pinfo, 1);
    else {
        pd.internal.assign(nC, 0.0);
        for (size_t ip = 0; ip < hm.patches.size(); ++ip) pd.patches[hm.patches[ip].name] = builtPatch(uFixes[ip] ? "zeroGradient" : "fixedValue");
    }
    bcDicts["p"] = pd.patches;
    std::vector<double> pb(nB, 0.0), pref(nB, 0.0);
    std::vector<int8_t> pk(nB);
    std::vector<char> pFixes(hm.patches.size(), 0);
    pNeedRef = true;
    for (size_t ip = 0; ip < hm.patches.size(); ++ip) {
        const Patch& pp = hm.patches[ip];
        const PatchFieldData& pf = pd.patches.at(pp.name);
        const std::string& t = pf.type;
        int8_t kind;
        if (t == "fixedValue") kind = BC_FIXED;
        else if (t == "zeroGradient") kind = BC_ZEROGRAD;
        else if (t == "totalPressure") kind = BC_TOTALP;
        else if (t == "inletOutlet") kind = BC_INLETOUTLET;
        else if (t == "calculated") kind = BC_CALC;
        else throw std::runtime_error("unsupported boundary condition " + t + " for " + opt.pName + " on " + pp.name);
        pFixes[ip] = kind == BC_FIXED || kind == BC_TOTALP || kind == BC_INLETOUTLET;
        if (pFixes[ip]) pNeedRef = false;
        std::vector<double> ref, val = pf.value;
        if (kind == BC_TOTALP) {
            ref = fieldEntry(pf.dict.at("p0"), pp.size, 1);
            if (pf.dict.wordOr("rho", "rho") != "rho" || pf.dict.wordOr("psi", "none") != "none") throw std::runtime_error("totalPressure: only kinematic (psi none) supported");
        }
        if (kind == BC_INLETOUTLET) ref = fieldEntry(pf.dict.at("inletValue"), pp.size, 1);
        if (!haveP) val.assign(pp.size, 0.0);
        for (int i = 0; i < pp.size; ++i) {
            const int j = pp.bstart + i; pk[j] = kind;
            if (kind == BC_ZEROGRAD) pb[j] = pd.internal[hm.owner[pp.start + i]];
            else if (!val.empty()) pb[j] = val[i];
            else if (kind == BC_TOTALP) pb[j] = ref[i];
            else if (kind != BC_CALC) throw std::runtime_error("no value for " + opt.pName + " on " + pp.name);
            if (!ref.empty()) pref[j] = ref[i];
        }
    }
    p.alloc(1, nC, nB); p.in.upload(pd.internal); p.b.upload(pb); p.ref.upload(pref); p.kind.upload(pk); p.hkind = pk;

    // ---- Phi: read if present, else zero; fixedValue where p fixes the value, zeroGradient elsewhere
    const bool havePhi = std::filesystem::exists(dir + "/Phi");
    VolFieldData fd;
    if (havePhi) fd = readVolField(dir + "/Phi", nC, pinfo, 1);
    else {
        fd.internal.assign(nC, 0.0);
        for (size_t ip = 0; ip < hm.patches.size(); ++ip) fd.patches[hm.patches[ip].name] = builtPatch(pFixes[ip] ? "fixedValue" : "zeroGradient");
    }
    bcDicts["Phi"] = fd.patches;
    std::vector<double> fb(nB, 0.0);
    std::vector<int8_t> fk(nB);
    phiNeedRef = true;
    for (auto& pp : hm.patches) {
        const PatchFieldData& pf = fd.patches.at(pp.name);
        int8_t kind;
        if (pf.type == "fixedValue") { kind = BC_FIXED; phiNeedRef = false; }
        else if (pf.type == "zeroGradient") kind = BC_ZEROGRAD;
        else throw std::runtime_error("unsupported boundary condition " + pf.type + " for Phi on " + pp.name);
        if (havePhi && kind == BC_FIXED && pf.value.empty()) throw std::runtime_error("no value for Phi on " + pp.name);
        for (int i = 0; i < pp.size; ++i) {
            const int j = pp.bstart + i; fk[j] = kind;
            if (kind == BC_ZEROGRAD) fb[j] = fd.internal[hm.owner[pp.start + i]];
            else if (havePhi) fb[j] = pf.value[i];
        }
    }
    Phi.alloc(1, nC, nB); Phi.in.upload(fd.internal); Phi.b.upload(fb); Phi.kind.upload(fk); Phi.hkind = fk;
}

PotentialFlow::PotentialFlow(const Mesh& mesh, const std::string& caseDir, const std::string& startTime, const PotentialOptions& o)
    : hm(mesh), ofs(mesh), opt(o)
{
    if (mesh.periodic.on) throw std::runtime_error("potential flow does not support half-domain periodicity yet");
    dmesh.upload(mesh); m = dmesh.view;
    const int nC = m.nC, nB = m.nB, nF = m.nF;
    readDictionaries(caseDir);
    zones = readMrf(mesh, caseDir);
    readFields(caseDir + "/" + startTime);
    if (phiNeedRef) refCell(mesh, caseDir, "Phi", phiRefCell, phiRefValue);
    if (opt.writep && pNeedRef) refCell(mesh, caseDir, opt.pName, pRefCell, pRefValue);
    phi.alloc(nF); gMSf.alloc(nF); divPhi.alloc(nC); grad.alloc(9 * size_t(nC)); gradB.alloc(9 * size_t(nB) + 9);
    ffcTmp.alloc(nF); dTmp.alloc(nC); bTmp.alloc(nC);
    M.alloc(1, m, false);
    const bool lsq = gradPhi.base == 1 || (opt.writep && (gradP.base == 1 || gradU.base == 1));
    if (lsq) leastSquaresVectors(m, lsInv, lsP, lsN);
}

// ===================================================================== operators
void PotentialFlow::flux(const double* u, const double* ub, double* out)
{
    DM mm = m; const int nC = m.nC, nB = m.nB;
    forEach(m.nF, [=] __device__(long f) {
        double s = 0.0;
        if (f < mm.nI) {
            const int P = mm.own[f], N = mm.nei[f];
            for (int d = 0; d < 3; ++d) { const double a = u[size_t(d) * nC + P], b = u[size_t(d) * nC + N]; s += mm.sf(d, f) * (mm.w[f] * (a - b) + b); }
        } else { const long j = f - mm.nI; s = mm.sf(0, f) * ub[j] + mm.sf(1, f) * ub[nB + j] + mm.sf(2, f) * ub[2 * size_t(nB) + j]; }
        out[f] = s;
    });
}

// MRF.makeRelative(phi) / MRF.makeAbsolute(phi), zone by zone
void PotentialFlow::mrfFlux(bool relative)
{
    DM mm = m; double* ph = phi;
    for (auto& z : zones) {
        DArray<int8_t> type; type.upload(z.face);
        const int8_t* t = type.p;
        const double O0 = z.Omega[0], O1 = z.Omega[1], O2 = z.Omega[2], x0 = z.origin[0], x1 = z.origin[1], x2 = z.origin[2];
        forEach(m.nF, [=] __device__(long f) {
            if (!t[f]) return;
            const double r0 = mm.cfc(0, f) - x0, r1 = mm.cfc(1, f) - x1, r2 = mm.cfc(2, f) - x2;
            const double rot = (O1 * r2 - O2 * r1) * mm.sf(0, f) + (O2 * r0 - O0 * r2) * mm.sf(1, f) + (O0 * r1 - O1 * r0) * mm.sf(2, f);
            if (!relative) ph[f] += rot;
            else if (f >= mm.nI && t[f] == 1) ph[f] = 0.0;   // included patch faces
            else ph[f] -= rot;
        });
        CK(cudaStreamSynchronize(curStream()));
    }
}

// adjustPhi(phi, U, p): scale the outflow of patches where U does not fix the value so that the fluxes balance
void PotentialFlow::adjustPhi()
{
    if (!pNeedRef) return;
    auto ph = phi.download();
    double massIn = 0, fixedOut = 0, adjustOut = 0, total = VSMALL;
    for (int f = 0; f < m.nI; ++f) total += std::fabs(ph[f]);
    const auto& uk = U.hkind;
    for (int j = 0; j < m.nB; ++j) {
        const double v = ph[m.nI + j];
        if (v < 0.0) massIn -= v;
        else if (uk[j] == BC_FIXED || uk[j] == BC_PIOV) fixedOut += v;
        else adjustOut += v;
    }
    double massCorr = 1.0;
    if (std::fabs(adjustOut) > VSMALL && std::fabs(adjustOut) / total > SMALL) massCorr = (massIn - fixedOut) / adjustOut;
    else if (std::fabs(fixedOut - massIn) / total > 1e-8) {
        char msg[320];
        std::snprintf(msg, sizeof msg, "Continuity error cannot be removed by adjusting the outflow. Check the velocity boundary conditions. "
                      "Total flux %g, specified inflow %g, specified outflow %g, adjustable outflow %g", total, massIn, fixedOut, adjustOut);
        throw std::runtime_error(msg);
    }
    for (int j = 0; j < m.nB; ++j)
        if ((uk[j] != BC_FIXED && uk[j] != BC_PIOV) && ph[m.nI + j] > 0.0) ph[m.nI + j] *= massCorr;
    phi.upload(ph);
}

void PotentialFlow::surfaceIntegrate(const double* ssf, double* out)
{
    DM mm = m;
    forEach(m.nC, [=] __device__(long c) {
        double s = 0.0;
        for (int k = mm.cfs[c]; k < mm.cfs[c + 1]; ++k) { const int f = mm.cf[k]; if (f >= mm.nI || mm.own[f] == c) s += ssf[f]; else s -= ssf[f]; }
        out[c] = s / mm.V[c];
    });
}

void PotentialFlow::gradient(Field& F, int c, GradSpec gs, double* gi, double* gb, int col, int ldc)
{
    FV v = view(F, m);
    gradComponent(m, v, c, gs, lsP, lsN, gi, gb, col, ldc);
}

// one corrector of fvm::laplacian(F) == su, F.correctBoundaryConditions() and, on the last one, nothing else:
// the matrix (M, with ffc) stays for the flux correction
void PotentialFlow::poisson(Field& F, GradSpec gs, double limit, const double* su, bool needRef, long refC, double refV,
                            const SolverCtl& ctl, const char* name, int corr)
{
    DM mm = m; const int nB = m.nB;
    gradient(F, 0, gs, grad, gradB, 0, 1);
    M.zero();
    double* g = gMSf;
    forEach(m.nF, [=] __device__(long f) { g[f] = 1.0 * mm.magSf[f]; });
    fvmLaplacian(m, M, 0, F, gMSf, 1.0, true, grad, limit, ffcTmp);
    double* src = M.source; double* dg = M.diag;
    forEach(m.nC, [=] __device__(long c) { src[c] += mm.V[c] * su[c]; });
    if (needRef) forEach(1, [=] __device__(long) { src[refC] += dg[refC] * refV; dg[refC] += dg[refC]; });
    double *d = dTmp, *b = bTmp; const double *ic = M.ic, *bc = M.bc;
    forEach(m.nC, [=] __device__(long c) {
        double dd = dg[c], bb = src[c];
        for (int k = mm.cfs[c]; k < mm.cfs[c + 1]; ++k) { const int f = mm.cf[k]; if (f < mm.nI) continue; dd += ic[f - mm.nI]; bb += bc[f - mm.nI]; }
        d[c] = dd; b[c] = bb;
    });
    // the matrix is the same for every corrector: factors / AMG hierarchy are reused
    const Perf P = pressureSolve ? pressureSolve(d, M.upper, b, F.in, ctl, corr > 0) : ofs.solve(d, M.upper, nullptr, b, F.in, ctl);
    ++nSolves;
    std::printf("%s:  Solving for %s, Initial residual = %g, Final residual = %g, No Iterations %d\n",
                pressureSolve ? "AMGX" : ctl.name.c_str(), name, P.init, P.fin, P.iters);
    FV v = view(F, m);
    forEach(nB, [=] __device__(long j) {
        const int8_t k = v.kind[j]; const int c = mm.own[mm.nI + j];
        if (k == BC_ZEROGRAD) v.b[j] = v.in[c];
        else if (k == BC_INLETOUTLET) { const double t = v.vf[j]; v.b[j] = (1 - t) * v.in[c] + t * v.ref[j]; }
    });
}

// fvc::reconstruct(phi) = inv(surfaceSum(SfHat*Sf)) & surfaceSum(SfHat*phi)
void PotentialFlow::reconstruct()
{
    DM mm = m; const int nC = m.nC; const double* ph = phi; double* u = U.in;
    forEach(nC, [=] __device__(long c) {
        double T[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, v[3] = {0, 0, 0};
        for (int k = mm.cfs[c]; k < mm.cfs[c + 1]; ++k) {
            const int f = mm.cf[k];
            for (int i = 0; i < 3; ++i) {
                const double n = mm.sf(i, f) / mm.magSf[f];
                for (int j = 0; j < 3; ++j) T[3 * i + j] += n * mm.sf(j, f);
                v[i] += n * ph[f];
            }
        }
        const double xx = T[0], xy = T[1], xz = T[2], yx = T[3], yy = T[4], yz = T[5], zx = T[6], zy = T[7], zz = T[8];
        const double det = xx * (yy * zz - yz * zy) - xy * (yx * zz - yz * zx) + xz * (yx * zy - yy * zx);
        const double I[9] = {yy * zz - zy * yz, xz * zy - xy * zz, xy * yz - xz * yy,
                             zx * yz - yx * zz, xx * zz - xz * zx, yx * xz - xx * yz,
                             yx * zy - yy * zx, xy * zx - xx * zy, xx * yy - yx * xy};
        for (int i = 0; i < 3; ++i) u[size_t(i) * nC + c] = (I[3 * i] / det) * v[0] + (I[3 * i + 1] / det) * v[1] + (I[3 * i + 2] / det) * v[2];
    });
}

// U.correctBoundaryConditions() (also the assignment U = reconstruct(phi) on zeroGradient / calculated patches)
void PotentialFlow::correctVelocityBCs()
{
    DM mm = m; FV v = view(U, m); const double* ph = phi;
    forEach(m.nB, [=] __device__(long j) {
        const int8_t k = v.kind[j]; const int P = mm.own[mm.nI + j];
        if (k == BC_INLETOUTLET || k == BC_PIOV) v.vf[j] = ph[mm.nI + j] < 0 ? 1.0 : 0.0;
        if (k == BC_ZEROGRAD || k == BC_CALC) { for (int c = 0; c < 3; ++c) v.b[c * v.nB + j] = v.I(c, P); }
        else if (k == BC_INLETOUTLET) { const double t = v.vf[j]; for (int c = 0; c < 3; ++c) v.b[c * v.nB + j] = (1 - t) * (v.I(c, P) + 0.0) + t * v.ref[c * v.nB + j]; }
        else if (k == BC_PIOV) {
            double T[3][3], dq[3]; piovT(mm, mm.nI + int(j), v.vf[j], T, dq);
            const double u0 = v.I(0, P), u1 = v.I(1, P), u2 = v.I(2, P);
            for (int c = 0; c < 3; ++c) v.b[c * v.nB + j] = 0.0 + (T[c][0] * u0 + T[c][1] * u1 + T[c][2] * u2);
        }
    });
}

// totalPressure / inletOutlet updateCoeffs with the current U and phi
void PotentialFlow::totalPressureUpdate()
{
    DM mm = m; double* pb = p.b; double* vf = p.vf; const double* pr = p.ref; const int8_t* pk = p.kind; const double* ph = phi; const double* ub = U.b; const int nB = m.nB;
    forEach(nB, [=] __device__(long j) {
        const double neg = ph[mm.nI + j] < 0 ? 1.0 : 0.0;
        if (pk[j] == BC_INLETOUTLET) vf[j] = neg;
        if (pk[j] != BC_TOTALP) return;
        const double u0 = ub[j], u1 = ub[nB + j], u2 = ub[2 * size_t(nB) + j];
        pb[j] = pr[j] - 0.5 * neg * (u0 * u0 + u1 * u1 + u2 * u2);
    });
}

// -writep: laplacian(p) + div(F & div(phi,U)) = 0 with the flow-direction filter F = sqr(U)/(|U|^2 + SMALL*avg)
void PotentialFlow::eulerPressure()
{
    DM mm = m; const int nC = m.nC, nB = m.nB, nF = m.nF, nI = m.nI;
    const double* u = U.in; const double* ub = U.b; const double* ph = phi;

    // fvc::div(phi,U)
    if (conv == Conv::LinearUpwind || conv == Conv::LUST) for (int c = 0; c < 3; ++c) gradient(U, c, gradU, grad, gradB, c, 3);
    DArray<double> face, A, S, W, Wb, divDiv;
    face.alloc(nF); A.alloc(3 * size_t(nC)); S.alloc(nC); W.alloc(3 * size_t(nC)); Wb.alloc(3 * size_t(nB)); divDiv.alloc(nC);
    const double* g = grad;
    for (int c = 0; c < 3; ++c) {
        double* fc = face; const Conv cv = conv;
        forEach(nF, [=] __device__(long f) {
            double uf;
            if (f < mm.nI) {
                const int P = mm.own[f], N = mm.nei[f];
                if (cv == Conv::Linear) uf = mm.w[f] * (u[size_t(c) * nC + P] - u[size_t(c) * nC + N]) + u[size_t(c) * nC + N];
                else {
                    const int cu = ph[f] > 0 ? P : N;   // upwind: pos0 / linearUpwind::correction: > 0
                    const int up = ph[f] >= 0 ? P : N;
                    uf = u[size_t(c) * nC + up];
                    if (cv == Conv::LinearUpwind || cv == Conv::LUST)
                        uf += (mm.cfc(0, f) - mm.cc(0, cu)) * g[size_t(c) * nC + cu] + (mm.cfc(1, f) - mm.cc(1, cu)) * g[size_t(3 + c) * nC + cu]
                            + (mm.cfc(2, f) - mm.cc(2, cu)) * g[size_t(6 + c) * nC + cu];
                    if (cv == Conv::LUST)   // 0.75 linear + 0.25 linearUpwind
                        uf = 0.75 * (mm.w[f] * (u[size_t(c) * nC + P] - u[size_t(c) * nC + N]) + u[size_t(c) * nC + N]) + 0.25 * uf;
                }
            } else uf = ub[size_t(c) * nB + f - mm.nI];
            fc[f] = ph[f] * uf;
        });
        surfaceIntegrate(face, A.p + size_t(c) * nC);
    }
    if (boundedU) surfaceIntegrate(phi, S); else S.zero();

    // F & div(phi,U), internal and boundary values
    DArray<double> sum; sum.alloc(1);
    devSum<1>(long(nC), [=] __device__(long i, double* s) { s[0] += u[i] * u[i] + u[nC + i] * u[nC + i] + u[2 * size_t(nC) + i] * u[2 * size_t(nC) + i]; }, sum);
    const double eps = SMALL * (sum.download()[0] / nC);
    const double* a = A; const double* s = S; double* w = W; double* wb = Wb;
    forEach(nC, [=] __device__(long c) {
        const double x = u[c], y = u[nC + c], z = u[2 * size_t(nC) + c];
        double d0 = a[c], d1 = a[nC + c], d2 = a[2 * size_t(nC) + c];
        d0 -= s[c] * x; d1 -= s[c] * y; d2 -= s[c] * z;
        const double den = x * x + y * y + z * z + eps;
        const double xx = x * x / den, xy = x * y / den, xz = x * z / den, yy = y * y / den, yz = y * z / den, zz = z * z / den;
        w[c] = xx * d0 + xy * d1 + xz * d2; w[nC + c] = xy * d0 + yy * d1 + yz * d2; w[2 * size_t(nC) + c] = xz * d0 + yz * d1 + zz * d2;
    });
    forEach(nB, [=] __device__(long j) {
        const int P = mm.own[mm.nI + j];
        const double x = ub[j], y = ub[nB + j], z = ub[2 * size_t(nB) + j];
        const double d0 = a[P] - s[P] * x, d1 = a[nC + P] - s[P] * y, d2 = a[2 * size_t(nC) + P] - s[P] * z;
        const double den = x * x + y * y + z * z + eps;
        const double xx = x * x / den, xy = x * y / den, xz = x * z / den, yy = y * y / den, yz = y * z / den, zz = z * z / den;
        wb[j] = xx * d0 + xy * d1 + xz * d2; wb[nB + j] = xy * d0 + yy * d1 + yz * d2; wb[2 * size_t(nB) + j] = xz * d0 + yz * d1 + zz * d2;
    });
    // fvc::div(F & div(phi,U)) with Gauss linear
    flux(W, Wb, face);
    surfaceIntegrate(face, divDiv);

    // fvm::laplacian(p) + divDivUU = 0
    DArray<double> su; su.alloc(nC);
    double* sp = su; const double* dd = divDiv;
    forEach(nC, [=] __device__(long c) { sp[c] = -dd[c]; });
    for (int nc = 0; nc <= nNonOrth; ++nc) {
        totalPressureUpdate();
        poisson(p, gradP, pLimit, su, pNeedRef, pRefCell, pRefValue, solP, opt.pName.c_str(), nc);
    }
    (void)nI;
}

// ===================================================================== solution
void PotentialFlow::solve()
{
    DM mm = m; const int nC = m.nC, nI = m.nI, nB = m.nB;
    // phi = fvc::flux(U) with the internal field zero
    U.in.zero();
    flux(U.in, U.b, phi);
    if (opt.initialiseUBCs) { correctVelocityBCs(); flux(U.in, U.b, phi); }

    mrfFlux(true);
    adjustPhi();

    surfaceIntegrate(phi, divPhi);
    for (int nc = 0; nc <= nNonOrth; ++nc)
        poisson(Phi, gradPhi, phiLimit, divPhi, phiNeedRef, phiRefCell, phiRefValue, solPhi, "Phi", nc);
    // phi -= PhiEqn.flux()
    {
        const double *up = M.upper, *x = Phi.in, *ic = M.ic, *bc = M.bc, *ffc = M.ffc; double* ph = phi;
        forEach(m.nF, [=] __device__(long f) {
            double fl;
            if (f < mm.nI) fl = up[f] * x[mm.nei[f]] - up[f] * x[mm.own[f]] + ffc[f];
            else { const long j = f - mm.nI; fl = ic[j] * x[mm.own[f]] - bc[j]; }
            ph[f] -= fl;
        });
    }
    mrfFlux(false);

    DArray<double> tmp, sum; tmp.alloc(nC); sum.alloc(2);
    surfaceIntegrate(phi, tmp);
    const double* t = tmp;
    devSum<2>(long(nC), [=] __device__(long i, double* s) { s[0] += mm.V[i] * fabs(t[i]); s[1] += mm.V[i]; }, sum);
    { const auto s = sum.download(); continuityError = s[0] / s[1]; }
    std::printf("Continuity error = %g\n", continuityError);

    reconstruct();
    correctVelocityBCs();

    DArray<double> fu; fu.alloc(m.nF);
    flux(U.in, U.b, fu);
    const double *a = fu, *ph = phi;
    devSum<2>(long(nI), [=] __device__(long i, double* s) { const double d = a[i] - ph[i]; s[0] += d * d; s[1] += mm.magSf[i]; }, sum);
    { const auto s = sum.download(); velocityError = std::sqrt(s[0]) / s[1]; }
    std::printf("Interpolated velocity error = %g\n", velocityError);

    if (opt.writep) { std::printf("\nCalculating approximate pressure field\n"); eulerPressure(); }
    (void)nB;
}

// ===================================================================== output
void PotentialFlow::write(const std::string& dir)
{
    std::filesystem::create_directories(dir);
    std::vector<PatchInfo> pinfo;
    for (auto& pp : hm.patches) pinfo.push_back(PatchInfo{pp.name, pp.kind == PatchKind::Wall ? "wall" : "patch", pp.size, pp.start});
    auto out = [&](Field& F, const std::string& name, const char* key, const char* cls, const char* dims) {
        const auto in = F.in.download(), b = F.b.download(); const int nc = F.nComp, nC = m.nC, nB = m.nB;
        std::vector<double> iv(in.size()); for (int i = 0; i < nC; ++i) for (int c = 0; c < nc; ++c) iv[size_t(i) * nc + c] = in[size_t(c) * nC + i];
        std::vector<std::vector<double>> pv;
        for (auto& pp : hm.patches) { std::vector<double> v(size_t(pp.size) * nc); for (int i = 0; i < pp.size; ++i) for (int c = 0; c < nc; ++c) v[size_t(i) * nc + c] = b[size_t(c) * nB + pp.bstart + i]; pv.push_back(std::move(v)); }
        writeVolField(dir + "/" + name, name, cls, dims, nc, iv, pinfo, pv, &bcDicts.at(key));
    };
    out(U, "U", "U", "volVectorField", "[0 1 -1 0 0 0 0]");
    if (opt.writep) out(p, opt.pName, "p", "volScalarField", "[0 2 -2 0 0 0 0]");
    if (opt.writePhi) out(Phi, "Phi", "Phi", "volScalarField", "[0 2 -1 0 0 0 0]");
    if (opt.writephi) {
        const auto ph = phi.download();
        std::vector<double> in(ph.begin(), ph.begin() + m.nI);
        std::vector<std::vector<double>> pv;
        for (auto& pp : hm.patches) pv.emplace_back(ph.begin() + pp.start, ph.begin() + pp.start + pp.size);
        writeVolField(dir + "/phi", "phi", "surfaceScalarField", "[0 3 -1 0 0 0 0]", 1, in, pinfo, pv);
    }
}

} // namespace gf
