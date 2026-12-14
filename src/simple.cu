// simple.cu: GPU twin of simpleFoam (v2512) + MRF + kOmegaSSTGamma (and its IDDES variant). See simple.cuh.
// Sequence and expression forms follow simpleFoam.C/UEqn.H/pEqn.H, kOmegaSSTBase::correct(),
// kOmegaSSTGamma::correctGammaInt() and the boundary-condition update/evaluate state machine.
#include "simple.cuh"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace gf {

Reducer& R() { static Reducer r; return r; }
SumBuf& SB() { static SumBuf b; return b; }

// ===================================================================== case configuration
static std::string norm(const Entry* e)
{
    if (!e) return "<missing>";
    std::string s;
    for (auto& t : e->tokens) { if (!s.empty()) s += ' '; s += t.kind == Token::NUMBER ? t.s : t.s; }
    return s;
}

static SolverCtl readCtl(const Dict& solvers, const std::string& field)
{
    const Entry* e = solvers.find(field);
    if (!e || !e->isDict()) throw std::runtime_error("no solver entry for " + field);
    const Dict& d = *e->dict;
    auto sw = [&](const char* k, bool def) {
        if (!d.find(k)) return def;
        const std::string w = d.word(k);
        return w == "yes" || w == "on" || w == "true";
    };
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

CaseConfig readCaseConfig(const std::string& caseDir)
{
    CaseConfig c;
    // transportProperties
    {
        Dict t = parseDictFile(caseDir + "/constant/transportProperties");
        if (t.wordOr("transportModel", "Newtonian") != "Newtonian") throw std::runtime_error("only Newtonian transport supported");
        c.nu = t.scalar("nu");
        if (t.find("rho")) c.rhoInf = t.scalar("rho");
    }
    // dynamicMeshDict (v2512 or OpenFOAM-13 layout): solid-body rotation of one cellZone
    if (std::filesystem::exists(caseDir + "/constant/dynamicMeshDict")) {
        Dict d = parseDictFile(caseDir + "/constant/dynamicMeshDict");
        const Dict* z = d.find("mover") ? &d.sub("mover") : &d;
        if (z->wordOr("dynamicFvMesh", "") != "staticFvMesh") {
            if (z->find("solidBodyMotionSolverCoeffs")) z = &z->sub("solidBodyMotionSolverCoeffs");
            if (z->word("motionSolver") != "solidBody" || z->word("solidBodyMotionFunction") != "rotatingMotion")
                throw std::runtime_error("dynamicMeshDict: only motionSolver solidBody with rotatingMotion is supported");
            c.zone = z->word("cellZone");
            const Dict& r = z->find("rotatingMotionCoeffs") ? z->sub("rotatingMotionCoeffs") : *z;
            auto ax = r.vec("axis"); const double ma = std::sqrt(ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]);
            const double om = r.find("rpm") ? r.scalar("rpm") * std::acos(-1.0) / 30.0 : r.scalar("omega");
            for (int i = 0; i < 3; ++i) c.Omega[i] = om * (ax[i] / ma);
            c.origin = r.vec("origin");
            c.moving = true; c.mrf = false;
        }
    }
    // MRFProperties: exactly one active zone
    if (!c.moving) {
        Dict d = parseDictFile(caseDir + "/constant/MRFProperties");
        int n = 0;
        for (auto& [k, e] : d.entries) {
            if (!e.isDict()) continue;
            const Dict& z = *e.dict;
            if (z.find("active") && z.word("active") == "no") continue;
            ++n; c.zone = z.word("cellZone");
            auto ax = z.vec("axis"); double ma = std::sqrt(ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]);
            double om = z.scalar("omega");
            for (int i = 0; i < 3; ++i) c.Omega[i] = om * (ax[i] / ma);
            c.origin = z.vec("origin");
            if (z.find("nonRotatingPatches") && !z.at("nonRotatingPatches").tokens.empty()) {
                for (auto& t : z.at("nonRotatingPatches").tokens) if (t.kind == Token::WORD) throw std::runtime_error("nonRotatingPatches not supported");
            }
        }
        if (n != 1) throw std::runtime_error("exactly one MRF zone supported");
    }
    // turbulenceProperties: RAS kOmegaSSTGamma, or LES kOmegaSSTGammaIDDES
    {
        Dict t = parseDictFile(caseDir + "/constant/turbulenceProperties");
        const std::string sim = t.word("simulationType");
        if (sim != "RAS" && sim != "LES") throw std::runtime_error("simulationType must be RAS or LES");
        c.iddes = sim == "LES";
        const Dict& ras = t.sub(sim);
        std::string model = ras.word(c.iddes ? "LESModel" : "RASModel");
        if (c.iddes) {
            if (model != "kOmegaSSTGammaIDDES") throw std::runtime_error("LESModel must be kOmegaSSTGammaIDDES, got " + model);
            if (ras.word("delta") != "IDDESDelta") throw std::runtime_error("LES delta must be IDDESDelta");
        }
        else if (model != "kOmegaSSTGamma" && model != "kOmegaSSTGammaDump") throw std::runtime_error("RASModel must be kOmegaSSTGamma, got " + model);
        c.kMin = ras.scalarOr("kMin", SMALL); c.omegaMin = ras.scalarOr("omegaMin", SMALL);
        const Entry* ce = ras.find(c.iddes ? "kOmegaSSTGammaIDDESCoeffs" : "kOmegaSSTGammaCoeffs");
        if (ce && ce->isDict()) {
            const Dict& d = *ce->dict;
            auto rd = [&](const char* k, double& v) { if (d.find(k)) v = d.scalar(k); };
            rd("alphaK1", c.alphaK1); rd("alphaK2", c.alphaK2); rd("alphaOmega1", c.alphaOmega1); rd("alphaOmega2", c.alphaOmega2);
            rd("gamma1", c.gamma1); rd("gamma2", c.gamma2); rd("beta1", c.beta1); rd("beta2", c.beta2); rd("betaStar", c.betaStar);
            rd("a1", c.a1); rd("b1", c.b1); rd("c1", c.c1);
            if (d.find("F3") && d.word("F3") != "no" && d.word("F3") != "false" && d.word("F3") != "off") throw std::runtime_error("F3 yes not supported");
            auto on = [&](const char* k) { const std::string w = d.word(k); return w == "yes" || w == "on" || w == "true"; };
            if (d.find("decayControl")) c.decayControl = on("decayControl");
            if (c.decayControl) { c.kInf = d.scalar("kInf"); c.omegaInf = d.scalar("omegaInf"); }
            rd("Flength", c.Flength); rd("ca2", c.ca2); rd("ce2", c.ce2); rd("sigmaGamma", c.sigmaGamma);
            rd("CTU1", c.CTU1); rd("CTU2", c.CTU2); rd("CTU3", c.CTU3); rd("CPG1", c.CPG1); rd("CPG1lim", c.CPG1lim);
            rd("CPG2", c.CPG2); rd("CPG2lim", c.CPG2lim); rd("CPG3", c.CPG3); rd("Ck", c.Ck); rd("CSEP", c.CSEP); rd("ReThetacLim", c.ReThetacLim);
            if (c.iddes) {
                rd("CDESkom", c.CDESkom); rd("CDESkeps", c.CDESkeps); rd("Cdt1", c.Cdt1); rd("Cdt2", c.Cdt2);
                rd("Cl", c.Cl); rd("Ct", c.Ct); rd("kappa", c.kappaDES);
                if (d.find("fe")) c.fe = on("fe");
                if (d.find("useSigma") && on("useSigma")) throw std::runtime_error("useSigma yes not supported");
            }
        }
        if (c.iddes && ras.find("IDDESDeltaCoeffs")) {
            const Dict& d = ras.sub("IDDESDeltaCoeffs");
            c.Cw = d.scalarOr("Cw", c.Cw);
            if (d.find("hmax") && d.word("hmax") != "maxDeltaxyz") throw std::runtime_error("IDDESDelta hmax must be maxDeltaxyz");
            const Dict& h = d.find("maxDeltaxyzCoeffs") ? d.sub("maxDeltaxyzCoeffs") : d;
            c.deltaCoeff = h.scalarOr("deltaCoeff", c.deltaCoeff);
        }
    }
    // fvSchemes: the twin implements exactly this set
    {
        Dict s = parseDictFile(caseDir + "/system/fvSchemes");
        auto need = [&](const char* sub, const char* key, const char* val) {
            std::string got = norm(s.sub(sub).find(key));
            if (got != val) throw std::runtime_error(std::string("unsupported scheme ") + sub + "/" + key + ": '" + got + "' (supported: '" + val + "')");
        };
        const std::string ddtName = norm(s.sub("ddtSchemes").find("default"));
        if (ddtName == "Euler") c.transient = true;
        else if (ddtName == "backward") c.transient = c.backward = true;
        else if (ddtName != "steadyState") throw std::runtime_error("unsupported ddt scheme '" + ddtName + "' (supported: steadyState, Euler, backward)");
        if (c.iddes && !c.transient) throw std::runtime_error("kOmegaSSTGammaIDDES needs a transient ddt scheme (Euler or backward)");
        if (c.moving && !c.transient) throw std::runtime_error("a moving mesh needs a transient ddt scheme (Euler or backward)");
        // gradient schemes: Gauss linear | leastSquares | cellLimited Gauss linear 1 | cellLimited leastSquares 1
        auto gradSpec = [&](const std::string& w, const std::string& what) {
            GradSpec g; std::string t = w;
            if (t.rfind("cellLimited ", 0) == 0) {
                g.limited = true; t = t.substr(12);
                if (t.size() < 2 || t.compare(t.size() - 2, 2, " 1") != 0) throw std::runtime_error("unsupported " + what + " scheme '" + w + "' (cellLimited needs limiter coefficient 1)");
                t.resize(t.size() - 2);
            }
            if (t == "Gauss linear") g.base = 0; else if (t == "leastSquares") g.base = 1;
            else throw std::runtime_error("unsupported " + what + " scheme '" + w + "' (supported: Gauss linear, leastSquares, optionally cellLimited <scheme> 1)");
            return g;
        };
        const Dict& gsd = s.sub("gradSchemes");
        c.gradDefault = gradSpec(norm(gsd.find("default")), "gradSchemes/default");
        auto gradFor = [&](const char* key, const GradSpec& dflt) { const Entry* e = gsd.find(key); return e ? gradSpec(norm(e), std::string("gradSchemes/") + key) : dflt; };
        c.gradP = gradFor("grad(p)", c.gradDefault); c.gradU = gradFor("grad(U)", c.gradDefault);
        c.gradK = gradFor("grad(k)", c.gradDefault); c.gradOmega = gradFor("grad(omega)", c.gradDefault); c.gradGamma = gradFor("grad(gammaInt)", c.gradDefault);
        // "bounded" is optional on every convection scheme
        auto conv = [&](const char* key, bool& bounded) {
            std::string got = norm(s.sub("divSchemes").find(key));
            bounded = got.rfind("bounded ", 0) == 0;
            return bounded ? got.substr(8) : got;
        };
        if (conv("div(phi,U)", c.boundedU) != "Gauss linearUpwind grad(U)") throw std::runtime_error("div(phi,U) must be [bounded] Gauss linearUpwind grad(U)");
        // k / omega convection: first-order upwind (default) or second-order linearUpwind with the default (unlimited Gauss linear) gradient
        auto convScheme = [&](const char* key, const char* grad, bool& linearUp, bool& bounded) {
            const std::string got = conv(key, bounded);
            if (got == "Gauss upwind") { linearUp = false; return; }
            if (got == std::string("Gauss linearUpwind ") + grad) {
                linearUp = true; return;
            }
            throw std::runtime_error(std::string("unsupported scheme divSchemes/") + key + ": '" + got + "' (supported: 'bounded Gauss upwind', 'bounded Gauss linearUpwind " + grad + "')");
        };
        convScheme("div(phi,k)", "grad(k)", c.kLinearUpwind, c.boundedK);
        convScheme("div(phi,omega)", "grad(omega)", c.omegaLinearUpwind, c.boundedOmega);
        if (conv("div(phi,gammaInt)", c.boundedGamma) != "Gauss limitedLinear 1") throw std::runtime_error("div(phi,gammaInt) must be [bounded] Gauss limitedLinear 1");
        need("divSchemes", "div((nuEff*dev2(T(grad(U)))))", "Gauss linear");
        need("interpolationSchemes", "default", "linear");
        // non-orthogonal correction: "corrected" (unlimited, snGradLimit < 0), "limited corrected X" or "limited X" (0 <= X <= 1);
        // the laplacian scheme and the default snGrad scheme must agree
        auto snGradLimit = [&](const std::string& w, const char* what) {
            if (w == "corrected") return -1.0;
            std::string num;
            if (w.rfind("limited corrected ", 0) == 0) num = w.substr(18);
            else if (w.rfind("limited ", 0) == 0) num = w.substr(8);
            else throw std::runtime_error(std::string("unsupported ") + what + " scheme '" + w + "' (supported: corrected, limited corrected X, limited X)");
            size_t used = 0; double x = std::stod(num, &used);
            if (used != num.size() || !(x >= 0 && x <= 1)) throw std::runtime_error(std::string(what) + " limit coefficient must be in [0,1]: '" + w + "'");
            return x;
        };
        std::string lap = norm(s.sub("laplacianSchemes").find("default")), sn = norm(s.sub("snGradSchemes").find("default"));
        if (lap.rfind("Gauss linear ", 0) != 0) throw std::runtime_error("unsupported laplacian scheme " + lap + " (supported: Gauss linear <snGrad scheme>)");
        const double l1 = snGradLimit(lap.substr(13), "laplacian"), l2 = snGradLimit(sn, "snGrad");
        if (l1 != l2) throw std::runtime_error("laplacian and snGrad schemes differ");
        c.snGradLimit = l1;
        if (s.find("wallDist") && s.sub("wallDist").word("method") != "meshWave") throw std::runtime_error("wallDist must be meshWave");
    }
    // fvSolution
    {
        Dict s = parseDictFile(caseDir + "/system/fvSolution");
        const Dict& sol = s.sub("solvers");
        c.solP = readCtl(sol, "p"); c.solU = readCtl(sol, "U"); c.solK = readCtl(sol, "k");
        c.solOmega = readCtl(sol, "omega"); c.solGamma = readCtl(sol, "gammaInt");
        const Dict& simple = s.sub(c.transient ? "PIMPLE" : "SIMPLE");
        auto yes = [&](const char* k, bool def) {
            if (!simple.find(k)) return def;
            const std::string w = simple.word(k);
            return w == "yes" || w == "on" || w == "true" || w == "1";
        };
        if (c.transient) {
            c.nOuter = int(simple.scalarOr("nOuterCorrectors", 1)); c.nCorr = int(simple.scalarOr("nCorrectors", 1));
            c.momentumPredictor = yes("momentumPredictor", true); c.turbOnFinalOnly = yes("turbOnFinalIterOnly", true);
            c.correctPhi = yes("correctPhi", true);
            if (c.nOuter < 1 || c.nCorr < 1) throw std::runtime_error("PIMPLE: nOuterCorrectors and nCorrectors must be >= 1");
        }
        c.nNonOrth = int(simple.scalarOr("nNonOrthogonalCorrectors", 0));
        if (simple.find("consistent")) { const std::string w = simple.word("consistent"); c.consistent = (w == "yes" || w == "on" || w == "true" || w == "1"); }
        if (!c.transient && simple.find("residualControl")) for (auto& [k, e] : simple.sub("residualControl").entries) c.residualControl[k] = norm(&e).empty() ? 0 : std::stod(norm(&e));
        auto finalCtl = [&](const char* name, const SolverCtl& base) { return sol.find(name) ? readCtl(sol, name) : base; };
        c.solPFinal = finalCtl("pFinal", c.solP); c.solUFinal = finalCtl("UFinal", c.solU); c.solKFinal = finalCtl("kFinal", c.solK);
        c.solOmegaFinal = finalCtl("omegaFinal", c.solOmega); c.solGammaFinal = finalCtl("gammaIntFinal", c.solGamma);
        c.solPcorr = finalCtl("pcorr", c.solPFinal);
        // transient: an equation without a relaxation entry is not relaxed (fvMatrix::relax())
        if (c.transient) c.relaxU = c.relaxK = c.relaxOmega = c.relaxGamma = 0;
        if (s.find("relaxationFactors")) {
            const Dict& rf = s.sub("relaxationFactors");
            if (rf.find("fields")) {
                const Dict& f = rf.sub("fields");
                if (f.find("p")) c.relaxP = f.scalar("p");
                if (f.find("pFinal")) c.relaxPFinal = f.scalar("pFinal");
            }
            if (rf.find("equations")) {
                const Dict& e = rf.sub("equations");
                auto rd = [&](const char* k, double& v) { if (e.find(k)) v = e.scalar(k); };
                rd("U", c.relaxU); rd("k", c.relaxK); rd("omega", c.relaxOmega); rd("gammaInt", c.relaxGamma);
                rd("UFinal", c.relaxUFinal); rd("kFinal", c.relaxKFinal); rd("omegaFinal", c.relaxOmegaFinal); rd("gammaIntFinal", c.relaxGammaFinal);
            }
        }
    }
    // controlDict
    {
        Dict d = parseDictFile(caseDir + "/system/controlDict");
        c.endIter = int(d.scalarOr("endTime", 2000)); c.writeInterval = int(d.scalarOr("writeInterval", 1000));
        if (c.transient) {
            c.deltaT = d.scalar("deltaT"); c.endTime = d.scalar("endTime");
            if (d.wordOr("adjustTimeStep", "no") != "no" && d.wordOr("adjustTimeStep", "no") != "off") throw std::runtime_error("adjustTimeStep not supported");
            const std::string wc = d.wordOr("writeControl", "timeStep");
            c.writeDeltaT = d.scalarOr("writeInterval", 0) * (wc == "timeStep" ? c.deltaT : 1.0);
        }
    }
    return c;
}

// ===================================================================== kernels / helpers
#define T9(i, j) ((3 * (i) + (j)))

// linear interpolation of cell values to faces: w*(P - N) + N ; boundary: b
void Simple::interp(const double* cin, const double* bin, double* out)
{
    DM mm = m;
    forEach(m.nF, [=] __device__(long f) {
        if (f < mm.nI) { const double P = cin[mm.own[f]], N = cin[mm.nei[f]]; out[f] = mm.w[f] * (P - N) + N; }
        else out[f] = bin[f - mm.nI];
    });
}

// fvc::surfaceIntegrate: (sum_own ssf - sum_nei ssf + sum_bnd ssf)/V, face order per cell
void Simple::surfaceIntegrate(const double* ssf, double* out)
{
    DM mm = m;
    forEach(m.nC, [=] __device__(long c) {
        double s = 0.0;
        for (int k = mm.cfs[c]; k < mm.cfs[c + 1]; ++k) { const int f = mm.cf[k]; if (f >= mm.nI || mm.own[f] == c) s += ssf[f]; else s -= ssf[f]; }
        out[c] = s / mm.V[c];
    });
}

// ---- leastSquaresVectors (OpenFOAM leastSquaresVectors::calcLeastSquaresVectors, 3-D, no coupled patches)
// d-vector: C[nei] - C[own] on internal faces, patch-normal delta n*(n & (Cf - Cn)) on boundary faces.
__device__ inline void lsDelta(const DM& mm, long f, double* d)
{
    const int P = mm.own[f];
    if (f < mm.nI) { for (int k = 0; k < 3; ++k) d[k] = mm.ccN(k, f) - mm.cc(k, P); }
    else {
        const double n0 = mm.nf(0, f), n1 = mm.nf(1, f), n2 = mm.nf(2, f);
        const double dn = n0 * (mm.cfc(0, f) - mm.cc(0, P)) + n1 * (mm.cfc(1, f) - mm.cc(1, P)) + n2 * (mm.cfc(2, f) - mm.cc(2, P));
        d[0] = n0 * dn; d[1] = n1 * dn; d[2] = n2 * dn;
    }
}
void Simple::buildLeastSquares()
{
    DM mm = m; const int nC = m.nC, nF = m.nF;
    lsInv.alloc(6 * size_t(nC)); lsP.alloc(3 * size_t(nF)); lsN.alloc(3 * size_t(nF));
    double* inv = lsInv; double *pv = lsP, *nv = lsN;
    forEach(nC, [=] __device__(long c) {
        double xx = 0, xy = 0, xz = 0, yy = 0, yz = 0, zz = 0;
        for (int k = mm.cfs[c]; k < mm.cfs[c + 1]; ++k) {
            const int f = mm.cf[k]; double d[3]; lsDelta(mm, f, d);
            if (f < mm.nI && mm.own[f] != c) for (int q = 0; q < 3; ++q) d[q] *= mm.sg(q, f);
            const double mag2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2], fb = mm.magSf[f] / mag2;
            const double wx = f < mm.nI ? (mm.own[f] == c ? (1 - mm.w[f]) : mm.w[f]) : 1.0;
            xx += wx * (fb * (d[0] * d[0])); xy += wx * (fb * (d[0] * d[1])); xz += wx * (fb * (d[0] * d[2]));
            yy += wx * (fb * (d[1] * d[1])); yz += wx * (fb * (d[1] * d[2])); zz += wx * (fb * (d[2] * d[2]));
        }
        const double det = xx * yy * zz + xy * yz * xz + xz * xy * yz - xx * yz * yz - xy * xy * zz - xz * yy * xz;
        inv[0 * size_t(nC) + c] = (yy * zz - yz * yz) / det; inv[1 * size_t(nC) + c] = (xz * yz - xy * zz) / det; inv[2 * size_t(nC) + c] = (xy * yz - yy * xz) / det;
        inv[3 * size_t(nC) + c] = (xx * zz - xz * xz) / det; inv[4 * size_t(nC) + c] = (xy * xz - xx * yz) / det; inv[5 * size_t(nC) + c] = (xx * yy - xy * xy) / det;
    });
    const double* iv = lsInv;
    forEach(nF, [=] __device__(long f) {
        double d[3]; lsDelta(mm, f, d);
        const double fb = mm.magSf[f] / (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        auto dot = [&](int c, double* r) {   // invDd[c] & d  (symmTensor xx xy xz yy yz zz)
            r[0] = iv[0 * size_t(nC) + c] * d[0] + iv[1 * size_t(nC) + c] * d[1] + iv[2 * size_t(nC) + c] * d[2];
            r[1] = iv[1 * size_t(nC) + c] * d[0] + iv[3 * size_t(nC) + c] * d[1] + iv[4 * size_t(nC) + c] * d[2];
            r[2] = iv[2 * size_t(nC) + c] * d[0] + iv[4 * size_t(nC) + c] * d[1] + iv[5 * size_t(nC) + c] * d[2];
        };
        double a[3]; dot(mm.own[f], a);
        if (f < mm.nI) {
            for (int k = 0; k < 3; ++k) d[k] *= mm.sg(k, f);
            double b[3]; dot(mm.nei[f], b);
            for (int k = 0; k < 3; ++k) { pv[size_t(k) * mm.nF + f] = (1 - mm.w[f]) * fb * a[k]; nv[size_t(k) * mm.nF + f] = -mm.w[f] * fb * b[k]; }
        } else for (int k = 0; k < 3; ++k) pv[size_t(k) * mm.nF + f] = fb * a[k];
    });
}

// Gradient of component c of F (Gauss linear or leastSquares), optionally cellLimited<minmod> 1 (cellLimitedGrad::calcGrad).
// Output: internal gi[(i*ldc + col)*nC + cell], boundary gb[(i*ldc + col)*nB + j], i = direction.
void Simple::gradScalar(const FV& F, int c, GradSpec gs, double* gi, double* gb, int col, int ldc)
{
    DM mm = m;
    const int nC = m.nC, nB = m.nB;
    const bool limited = gs.limited, lsq = gs.base == 1; const double *lP = lsP, *lN = lsN;
    const bool vec = F.nComp == 3;   // a vector component changes sign across the periodic boundary
    forEach(nC, [=] __device__(long cell) {
        double g[3] = {0, 0, 0};
        const double* vin = F.in + size_t(c) * nC; const double* vb = F.b + size_t(c) * nB;
        if (lsq) {   // leastSquaresGrad::calcGrad, faces in OpenFOAM order (internal by index, then boundary)
            const double vc = vin[cell];
            for (int k = mm.cfs[cell]; k < mm.cfs[cell + 1]; ++k) {
                const int f = mm.cf[k];
                if (f < mm.nI) {
                    const double s = vec ? mm.sg(c, f) : 1.0;
                    const double dv = mm.own[f] == cell ? s * vin[mm.nei[f]] - vin[mm.own[f]] : vin[mm.nei[f]] - s * vin[mm.own[f]];
                    if (mm.own[f] == cell) for (int d = 0; d < 3; ++d) g[d] += lP[size_t(d) * mm.nF + f] * dv;
                    else for (int d = 0; d < 3; ++d) g[d] -= lN[size_t(d) * mm.nF + f] * dv;
                } else { const double dv = vb[f - mm.nI] - vc; for (int d = 0; d < 3; ++d) g[d] += lP[size_t(d) * mm.nF + f] * dv; }
            }
        } else {
        // one pass over the faces: the Gauss gradient and (for the limiter) the neighbour extrema, since each face
        // value is loaded anyway. The accumulation order per component is unchanged.
        for (int k = mm.cfs[cell]; k < mm.cfs[cell + 1]; ++k) {
            const int f = mm.cf[k];
            const bool plus = f >= mm.nI || mm.own[f] == cell;
            double ssf;
            if (f < mm.nI) {
                const double s = vec ? mm.sg(c, f) : 1.0;
                const double P = vin[mm.own[f]], N = s * vin[mm.nei[f]]; ssf = mm.w[f] * (P - N) + N;
                if (!plus) ssf *= s;
            } else ssf = vb[f - mm.nI];
            for (int d = 0; d < 3; ++d) { if (plus) g[d] += mm.sf(d, f) * ssf; else g[d] -= mm.sg(d, f) * mm.sf(d, f) * ssf; }
        }
        for (int d = 0; d < 3; ++d) g[d] /= mm.V[cell];
        }
        if (limited) {
            const double vc = vin[cell];
            double mx = vc, mn = vc;
            for (int k = mm.cfs[cell]; k < mm.cfs[cell + 1]; ++k) {
                const int f = mm.cf[k];
                const double o = f < mm.nI ? (vec ? mm.sg(c, f) : 1.0) * (mm.own[f] == cell ? vin[mm.nei[f]] : vin[mm.own[f]]) : vb[f - mm.nI];
                mx = fmax(mx, o); mn = fmin(mn, o);
            }
            mx -= vc; mn -= vc;
            double lim = 1.0;
            for (int k = mm.cfs[cell]; k < mm.cfs[cell + 1]; ++k) {
                const int f = mm.cf[k];
                const bool nb = f < mm.nI && mm.own[f] != cell;
                double ex = 0.0;
                for (int d = 0; d < 3; ++d) ex += ((nb ? mm.cfN(d, f) : mm.cfc(d, f)) - mm.cc(d, cell)) * g[d];
                double r;
                if (ex > SMALL) r = mx / ex; else if (ex < -SMALL) r = mn / ex; else continue;
                lim = fmin(lim, fmin(r, 1.0));
            }
            for (int d = 0; d < 3; ++d) g[d] *= lim;
        }
        for (int d = 0; d < 3; ++d) gi[size_t(d * ldc + col) * nC + cell] = g[d];
    });
    // boundary: extrapolated + n*(snGrad - n & g)
    forEach(nB, [=] __device__(long j) {
        const int f = mm.nI + int(j), P = mm.own[f];
        const double n0 = mm.nf(0, f), n1 = mm.nf(1, f), n2 = mm.nf(2, f);
        const double g0 = gi[size_t(0 * ldc + col) * nC + P], g1 = gi[size_t(1 * ldc + col) * nC + P], g2 = gi[size_t(2 * ldc + col) * nC + P];
        const double corr = bcSnGrad(mm, F, c, int(j)) - (n0 * g0 + n1 * g1 + n2 * g2);
        gb[size_t(0 * ldc + col) * nB + j] = g0 + n0 * corr;
        gb[size_t(1 * ldc + col) * nB + j] = g1 + n1 * corr;
        gb[size_t(2 * ldc + col) * nB + j] = g2 + n2 * corr;
    });
}

void Simple::gradField(Field& F, double* gi, double* gb)
{
    FV v = view(F, m);
    if (F.nComp == 1) gradScalar(v, 0, F.gs, gi, gb, 0, 1);
    else for (int c = 0; c < 3; ++c) gradScalar(v, c, F.gs, gi, gb, c, 3);
}

// mixed-type valueFraction update (inletOutlet: neg(phi); pressureInletOutletVelocity: neg(phi) flag)
void Simple::updateMixedVF(Field& F)
{
    DM mm = m; const double* ph = phi; double* vf = F.vf; const int8_t* kd = F.kind;
    forEach(m.nB, [=] __device__(long j) {
        if (kd[j] == BC_INLETOUTLET || kd[j] == BC_PIOV) vf[j] = ph[mm.nI + j] < 0 ? 1.0 : 0.0;
    });
}

// evaluate(): boundary values from internal values (fixed-like and calculated patches unchanged)
void Simple::evaluateBCs(Field& F)
{
    DM mm = m; FV v = view(F, m);
    forEach(m.nB, [=] __device__(long j) {
        const int8_t k = v.kind[j]; const int P = mm.own[mm.nI + j];
        if (k == BC_ZEROGRAD) { for (int c = 0; c < v.nComp; ++c) v.b[c * v.nB + j] = v.I(c, P); }
        else if (k == BC_SLIPMOVE) { for (int c = 0; c < 3; ++c) v.b[c * v.nB + j] = slipValue(mm, v, c, int(j)); }
        else if (k == BC_INLETOUTLET) { const double t = v.vf[j]; for (int c = 0; c < v.nComp; ++c) v.b[c * v.nB + j] = (1 - t) * (v.I(c, P) + 0.0) + t * v.ref[c * v.nB + j]; }
        else if (k == BC_PIOV) {
            double T[3][3], dq[3]; piovT(mm, mm.nI + int(j), v.vf[j], T, dq);
            const double u0 = v.I(0, P), u1 = v.I(1, P), u2 = v.I(2, P);
            for (int c = 0; c < 3; ++c) v.b[c * v.nB + j] = 0.0 + (T[c][0] * u0 + T[c][1] * u1 + T[c][2] * u2);
        }
    });
}

// MRFZone::correctBoundaryVelocity: included (non-coupled) boundary faces of zone cells get Omega ^ (Cf - origin)
void Simple::mrfCorrectBoundaryVelocity()
{
    DM mm = m; double* ub = U.b; const double O0 = cfg.Omega[0], O1 = cfg.Omega[1], O2 = cfg.Omega[2];
    const double x0 = cfg.origin[0], x1 = cfg.origin[1], x2 = cfg.origin[2]; const int nB = m.nB;
    forEach(nB, [=] __device__(long j) {
        const int f = mm.nI + int(j);
        if (mm.mrfFace[f] != 1) return;
        const double r0 = mm.cfc(0, f) - x0, r1 = mm.cfc(1, f) - x1, r2 = mm.cfc(2, f) - x2;
        ub[j] = O1 * r2 - O2 * r1; ub[nB + j] = O2 * r0 - O0 * r2; ub[2 * nB + j] = O0 * r1 - O1 * r0;
    });
}

// fvm::laplacian(gamma, F) (gaussLaplacianScheme, scalar gamma, limited corrected snGrad) added with `sign`
// gammaMagSf: nF face values (internal + boundary). gradIn: gradient (ldc = nComp) used by the correction.
void Simple::laplacian(Matrix& M, int comp0, Field& F, const double* gMSf, double sign, bool storeFFC, const double* gradIn)
{
    DM mm = m; FV v = view(F, m);
    const int nc = F.nComp, nC = m.nC, nB = m.nB, nI = m.nI;
    const double lc = cfg.snGradLimit;
    double* up = M.upper; double* lo = M.asym ? M.lower.p : nullptr; double* dg = M.diag;
    // off-diagonals and negSumDiag in one cell-parallel pass: each internal face is written once, by its owner
    // (up/lo), while the diagonal sums every internal face of the cell in cfs order, as before
    forEach(nC, [=] __device__(long c) {
        double s = 0.0;
        for (int k = mm.cfs[c]; k < mm.cfs[c + 1]; ++k) {
            const int f = mm.cf[k];
            if (f >= mm.nI) continue;
            const double u = mm.ndc[f] * gMSf[f];
            s -= u;
            if (mm.own[f] == c) { up[f] += sign * u; if (lo) lo[f] += sign * u; }
        }
        dg[c] += sign * s;
    });
    // boundary coefficients
    double* ic = M.ic; double* bc = M.bc;
    forEach(nB, [=] __device__(long j) {
        const double pg = gMSf[nI + j];
        for (int c = 0; c < nc; ++c) {
            double gic, gbc; bcGradCoeffs(mm, v, c, int(j), gic, gbc);
            ic[(comp0 + c) * nB + j] += sign * (pg * gic);
            bc[(comp0 + c) * nB + j] += sign * (-pg * gbc);
        }
    });
    // explicit limited non-orthogonal correction: faceFlux corr = gammaMagSf * limiter * (cv & interp(grad))
    double* ffc = fTmp;  // nc*nF scratch
    forEach(nI, [=] __device__(long f) {
        const int P = mm.own[f], N = mm.nei[f];
        double corr[3], cm2 = 0.0, un2 = 0.0;
        for (int c = 0; c < nc; ++c) {
            double s = 0.0;
            for (int d = 0; d < 3; ++d) {
                const double sc = nc == 3 ? mm.sg(c, f) : 1.0;
                const double gP = gradIn[size_t(d * nc + c) * nC + P], gN = mm.sg(d, f) * sc * gradIn[size_t(d * nc + c) * nC + N];
                s += mm.cv[d * mm.nF + f] * (mm.w[f] * (gP - gN) + gN);
            }
            corr[c] = s; cm2 += s * s;
            const double sg = mm.ndc[f] * ((nc == 3 ? mm.sg(c, f) : 1.0) * v.I(c, N) - v.I(c, P)); un2 += sg * sg;
        }
        const double lim = lc < 0 ? 1.0 : fmin(lc * sqrt(un2) / ((1 - lc) * sqrt(cm2) + SMALL), 1.0);   // lc < 0: plain 'corrected'
        for (int c = 0; c < nc; ++c) ffc[size_t(c) * mm.nF + f] = gMSf[f] * (lim * corr[c]);
    });
    forEach(nB, [=] __device__(long j) { for (int c = 0; c < nc; ++c) ffc[size_t(c) * mm.nF + nI + j] = 0.0; });
    double* src = M.source;
    for (int c = 0; c < nc; ++c) {
        const double* fc = ffc + size_t(c) * m.nF;
        forEach(nC, [=] __device__(long cell) {
            double s = 0.0;
            for (int k = mm.cfs[cell]; k < mm.cfs[cell + 1]; ++k) { const int f = mm.cf[k]; if (f >= mm.nI || mm.own[f] == cell) s += fc[f]; else s -= (nc == 3 ? mm.sg(c, f) : 1.0) * fc[f]; }
            src[(comp0 + c) * nC + cell] -= sign * (mm.V[cell] * (s / mm.V[cell]));
        });
    }
    if (storeFFC) { if (M.ffc.n != size_t(nI)) M.ffc.alloc(nI); CK(cudaMemcpyAsync(M.ffc.p, ffc, sizeof(double) * nI, cudaMemcpyDeviceToDevice, curStream())); }
}

// gaussConvectionScheme::fvmDiv coefficients with given face weights (internal faces); boundary weights irrelevant
void Simple::convectionUpwind(Matrix& M, Field& F, const double* wts)
{
    DM mm = m; FV v = view(F, m); const double* ph = phi;
    double* up = M.upper; double* lo = M.lower; double* dg = M.diag; double* ic = M.ic; double* bc = M.bc;
    const int nc = F.nComp, nB = m.nB, nI = m.nI;
    forEach(nI, [=] __device__(long f) { const double l = -wts[f] * ph[f]; lo[f] += l; up[f] += l + ph[f]; });
    forEach(m.nC, [=] __device__(long c) {
        double s = 0.0;
        for (int k = mm.cfs[c]; k < mm.cfs[c + 1]; ++k) {
            const int f = mm.cf[k]; if (f >= mm.nI) continue;
            const double l = -wts[f] * ph[f];
            if (mm.own[f] == c) s -= l; else s -= (l + ph[f]);
        }
        dg[c] += s;
    });
    forEach(nB, [=] __device__(long j) {
        const double F_ = ph[nI + j];
        for (int c = 0; c < nc; ++c) { double vic, vbc; bcValueCoeffs(mm, v, c, int(j), vic, vbc); ic[c * nB + j] += F_ * vic; bc[c * nB + j] += -F_ * vbc; }
    });
}

// linearUpwind<scalar>::correction as added by gaussConvectionScheme::fvmDiv:
// source -= V*surfaceIntegrate(phi*((Cf - C_up) & grad(psi)_up)); g is the 3*nC cell gradient (layout g[d*nC + cell]).
void Simple::linearUpwindCorrection(Matrix& M, const double* g)
{
    DM mm = m; const double* ph = phi; double* fc = fTmp; double* src = M.source; const int nC = m.nC;
    forEach(m.nF, [=] __device__(long f) {
        if (f >= mm.nI) { fc[f] = 0.0; return; }
        const int cu = ph[f] > 0 ? mm.own[f] : mm.nei[f];
        const bool nb = cu != mm.own[f];
        const double d0 = (nb ? mm.cfN(0, f) : mm.cfc(0, f)) - mm.cc(0, cu), d1 = (nb ? mm.cfN(1, f) : mm.cfc(1, f)) - mm.cc(1, cu), d2 = (nb ? mm.cfN(2, f) : mm.cfc(2, f)) - mm.cc(2, cu);
        fc[f] = ph[f] * (d0 * g[cu] + d1 * g[nC + cu] + d2 * g[2 * nC + cu]);
    });
    forEach(nC, [=] __device__(long cell) {
        double sum = 0.0;
        for (int q = mm.cfs[cell]; q < mm.cfs[cell + 1]; ++q) { const int f = mm.cf[q]; sum += (f >= mm.nI || mm.own[f] == cell) ? fc[f] : -fc[f]; }
        src[cell] -= mm.V[cell] * (sum / mm.V[cell]);
    });
}

// bounded: - fvm::Sp(fvc::surfaceIntegrate(phi), psi)
void Simple::boundedSp(Matrix& M)
{
    surfaceIntegrate(phi, bTmp);  // bTmp: private scratch (wk* may hold live gradients here)
    DM mm = m; double* dg = M.diag; const double* si = bTmp;
    forEach(m.nC, [=] __device__(long c) { dg[c] -= mm.V[c] * si[c]; });
}

// fvMatrix::relax(alpha)
void Simple::relax(Matrix& M, Field& F, double alpha)
{
    if (alpha <= 0) return;
    DM mm = m; FV v = view(F, m);
    double* dg = M.diag; const double* up = M.upper; const double* lo = M.L(); double* src = M.source; const double* ic = M.ic;
    const int nc = F.nComp, nC = m.nC, nB = m.nB;
    forEach(nC, [=] __device__(long c) {
        const double D0 = dg[c];
        double D = D0, sumOff = 0.0;
        for (int k = mm.cfs[c]; k < mm.cfs[c + 1]; ++k) {
            const int f = mm.cf[k];
            if (f < mm.nI) sumOff += mm.own[f] == c ? fabs(up[f]) : fabs(lo[f]);
        }
        for (int k = mm.cfs[c]; k < mm.cfs[c + 1]; ++k) {
            const int f = mm.cf[k]; if (f < mm.nI) continue; const int j = f - mm.nI;
            double cm = 0.0; for (int q = 0; q < nc; ++q) cm = fmax(cm, fabs(ic[q * nB + j]));
            D += cm;
        }
        D = fmax(fabs(D), sumOff);
        D /= alpha;
        for (int k = mm.cfs[c]; k < mm.cfs[c + 1]; ++k) {
            const int f = mm.cf[k]; if (f < mm.nI) continue; const int j = f - mm.nI;
            double cmn = ic[j]; for (int q = 1; q < nc; ++q) cmn = fmin(cmn, ic[q * nB + j]);
            D -= cmn;
        }
        dg[c] = D;
        for (int q = 0; q < nc; ++q) src[q * nC + c] += (D - D0) * v.I(q, c);
    });
}

// solve component c of M for F (fvMatrix::solveSegregated): diag + internalCoeffs_c, source + boundaryCoeffs_c
void Simple::solveMatrix(Matrix& M, Field& F, int c, const SolverCtl& ctl, bool symmetric, const char* name, bool reuseMatrix)
{
    if (int(slotNames.size()) >= int(slots.n)) throw std::runtime_error("too many solves per iteration");
    SolveState* st = slots.p + slotNames.size(); slotNames.push_back(name);
    DM mm = m; const int nC = m.nC, nB = m.nB;
    const double *dg = M.diag, *ic = M.ic, *bc = M.bc, *src = M.source;
    double *d = dTmp, *b = bTmp;
    forEach(nC, [=] __device__(long cell) {
        double dd = dg[cell], bb = src[c * nC + cell];
        for (int k = mm.cfs[cell]; k < mm.cfs[cell + 1]; ++k) {   // boundary faces in patch order (addBoundaryDiag/Source)
            const int f = mm.cf[k]; if (f < mm.nI) continue; const int j = f - mm.nI;
            dd += ic[c * nB + j]; bb += bc[c * nB + j];
        }
        d[cell] = dd; b[cell] = bb;
    });
    double* x = F.in.p + size_t(c) * nC;
    // vector components that change sign across the periodic boundary couple with negated coefficients
    const double *upC = M.upper, *loC = M.asym ? M.lower.p : nullptr;
    if (F.nComp == 3 && m.cyc && m.rs[c] < 0) {
        const size_t nI = m.nI;
        if (perUp.n != nI) { perUp.alloc(nI); perLo.alloc(nI); }
        double *u = perUp, *l = perLo; const double *u0 = M.upper, *l0 = M.L(); const double sc = m.rs[c];
        forEach(m.nI, [=] __device__(long f) { const double s = mm.cyc[f] ? sc : 1.0; u[f] = s * u0[f]; l[f] = s * l0[f]; });
        upC = u; if (loC) loC = l;
    }
    if (pressureSolve && (&F == &p || &F == &pcorr)) {
        if (!symmetric) throw std::runtime_error("external pressure backend requires symmetric matrix");
        const Perf P = pressureSolve(d, M.upper, b, x, ctl, reuseMatrix);
        const SolveState h{0, P.init, P.fin, 0, 0, 0, P.iters, 0};
        CK(cudaMemcpy(st, &h, sizeof h, cudaMemcpyHostToDevice));
        return;
    }
    if (ctl.name != "PBiCGStab") { ofs.solveAsync(d, upC, symmetric ? nullptr : loC, b, x, ctl, st, reuseMatrix); return; }
    // PBiCGStab: Jacobi-preconditioned BiCGStab (used only by the tight-tolerance twin tests, where the
    // solution is converged to round-off and the iterate path is irrelevant)
    const double *up = upC, *lo = loC ? loC : upC; double* val = csrVal;
    forEach(nC, [=] __device__(long cell) {
        for (int k = mm.rowStart[cell]; k < mm.rowStart[cell + 1]; ++k) val[k] = mm.nzUp[k] ? up[mm.nzFace[k]] : lo[mm.nzFace[k]];
    });
    const Perf P = ls.solve(d, val, b, x, symmetric, ctl);
    const SolveState h{0, P.init, P.fin, 0, 0, 0, P.iters, 0};
    CK(cudaMemcpy(st, &h, sizeof h, cudaMemcpyHostToDevice));
}

// bound(): psi = max(max(psi, average(max(psi, lower))*pos0(-psi)), lower) when min(psi) < lower
void Simple::bound(Field& F, double lower)
{
    const int nC = m.nC, nB = m.nB; double* in = F.in; double* b = F.b;
    // count of values below lower (device); the update below is skipped when it is zero
    double* nLow = boundCount;
    devSum<1>(long(nC) + nB, [=] __device__(long i, double* a) { const double v = i < nC ? in[i] : b[i - nC]; if (v < lower) a[0] += 1.0; }, nLow);
    // fvc::average(max(vsf, lower)): sum(magSf*interpolate)/sum(magSf) over cell faces
    DM mm = m; double* tmp = boundTmp;
    forEach(nC, [=] __device__(long c) {
        double s = 0.0, a = 0.0;
        for (int k = mm.cfs[c]; k < mm.cfs[c + 1]; ++k) {
            const int f = mm.cf[k]; double vf;
            if (f < mm.nI) { const double P = fmax(in[mm.own[f]], lower), N = fmax(in[mm.nei[f]], lower); vf = mm.w[f] * (P - N) + N; }
            else vf = fmax(b[f - mm.nI], lower);
            s += mm.magSf[f] * vf; a += mm.magSf[f];
        }
        tmp[c] = s / a;
    });
    forEach(nC, [=] __device__(long c) { if (*nLow == 0.0) return; const double v = in[c]; in[c] = fmax(fmax(v, tmp[c] * (-v >= 0 ? 1.0 : 0.0)), lower); });
    forEach(nB, [=] __device__(long j) { if (*nLow == 0.0) return; b[j] = fmax(b[j], lower); });
}

// ===================================================================== construction / fields
// boundary patches of the non-conformal interface; they exist only in memory
static bool isNccPatch(const std::string& n) { return n.rfind("nccWall", 0) == 0 || n.rfind("nccError", 0) == 0; }
static int8_t bcKindFor(const std::string& field, const std::string& t)
{
    if (t == "fixedValue") return BC_FIXED;
    if (field == "U" && (t == "noSlip" || t == "movingWallVelocity")) return BC_FIXED;
    if (t == "zeroGradient") return BC_ZEROGRAD;
    if (t == "inletOutlet") return BC_INLETOUTLET;
    if (t == "calculated") return BC_CALC;
    if (field == "U" && t == "pressureInletOutletVelocity") return BC_PIOV;
    if (field == "p" && t == "totalPressure") return BC_TOTALP;
    if (field == "k" && t == "kLowReWallFunction") return BC_KLOWRE;
    if (field == "omega" && t == "omegaWallFunction") return BC_OMEGAWF;
    if (field == "nut" && t == "nutLowReWallFunction") return BC_NUTLOWRE;
    throw std::runtime_error("unsupported boundary condition " + t + " for " + field);
}

Simple::Simple(const Mesh& mesh, const std::string& caseDir, const std::string& startTime, const CaseConfig& c)
    : hm(mesh), cfg(c), ls((dmesh.upload(mesh), dmesh.view)), ofs(mesh)
{
    m = dmesh.view;
    const int nC = m.nC, nB = m.nB, nF = m.nF;
    if (hm.periodic.on) {
        if (cfg.moving) throw std::runtime_error("periodic half domain: moving meshes are not supported (MRF only)");
        for (int d = 0; d < 3; ++d) if (hm.periodic.sign[d] < 0 && cfg.Omega[d] != 0)
            throw std::runtime_error("periodic half domain: the MRF axis differs from the periodic rotationAxis");
    }
    U.alloc(3, nC, nB); p.alloc(1, nC, nB); k.alloc(1, nC, nB); omega.alloc(1, nC, nB); nut.alloc(1, nC, nB); gam.alloc(1, nC, nB); yF.alloc(1, nC, nB);
    U.gs = cfg.gradU; p.gs = cfg.gradP; k.gs = cfg.gradK; omega.gs = cfg.gradOmega; gam.gs = cfg.gradGamma; nut.gs = yF.gs = cfg.gradDefault;
    Pklim.alloc(nC); Pklim.zero(); pPrevIn.alloc(nC); pPrevB.alloc(nB);
    gradU.alloc(9 * size_t(nC)); gradUb.alloc(9 * size_t(nB)); tGradU.alloc(9 * size_t(nC)); tGradUb.alloc(9 * size_t(nB));
    rAU.alloc(nC); rAtU.alloc(nC); H1c.alloc(nC); HbyA.alloc(3 * size_t(nC)); HbyAb.alloc(3 * size_t(nB)); Hcell.alloc(3 * size_t(nC));
    divU.alloc(nC); S2.alloc(nC); S2b.alloc(nB); GbyNu0.alloc(nC); G.alloc(nC); CDk.alloc(nC); CDkb.alloc(nB);
    F1.alloc(nC); F1b.alloc(nB); F23.alloc(nC); F23b.alloc(nB); gVort.alloc(nC); gS.alloc(nC); gdVdy.alloc(nC);
    dTmp.alloc(nC); bTmp.alloc(nC); xTmp.alloc(nC);
    for (auto* a : {&wk1, &wk2, &wk3, &wk4}) a->alloc(size_t(nC) * 9);
    slots.alloc(cfg.transient ? 16 + size_t(cfg.nOuter) * (6 + cfg.nCorr * (cfg.nNonOrth + 1)) : 64);
    boundCount.alloc(1); boundTmp.alloc(nC);
    if (cfg.iddes) { fdTilda.alloc(nC); fdTilda.zero(); }
    allocMeshArrays();
    phi.alloc(nF);
    readFields(caseDir + "/" + startTime);
    // wall distance field: wall fixedValue, other patches zeroGradient
    {
        yF.in.upload(hm.y); yF.b.upload(hm.yB);
        std::vector<int8_t> kd(nB); for (int j = 0; j < nB; ++j) kd[j] = hm.patches[hm.bfacePatch[j]].kind == PatchKind::Wall ? BC_FIXED : BC_ZEROGRAD;
        yF.hkind = kd; yF.kind.upload(kd);
    }
    // IDDESDelta with hmax = maxDeltaxyz (geometric per-cell constants, like the wall distance)
    if (cfg.iddes) {
        std::vector<double> h(nC), d(nC);
        for (int i = 0; i < nC; ++i) {
            h[i] = cfg.deltaCoeff * hm.hFace[i];
            d[i] = std::min(std::max(std::max(cfg.Cw * hm.y[i], cfg.Cw * h[i]), hm.wallSpan[i]), h[i]);
        }
        hmax.upload(h); delta.upload(d);
    }
    // turbulence model construction: bound(k), bound(omega); validate() -> correctNut()
    bound(k, cfg.kMin); bound(omega, cfg.omegaMin);
    correctNutInitial();
    if (cfg.transient) initTransient();
}

// everything whose size or content depends on the face addressing (rebuilt after a mesh motion)
void Simple::allocMeshArrays()
{
    const int nF = m.nF, nB = m.nB;
    buildLeastSquares();
    phiHbyA.alloc(nF);
    MU.alloc(3, m, true); MU2.alloc(3, m, true); Mp.alloc(1, m, false); Mk.alloc(1, m, true); Momega.alloc(1, m, true); Mgam.alloc(1, m, true);
    Mp.ffc.free();
    csrVal.alloc(m.rowStart ? hm.rowStart.back() : 0);
    sTmp.alloc(9 * size_t(nF)); fTmp.alloc(3 * size_t(nF)); fTmp2.alloc(3 * size_t(nF)); fTmp3.alloc(9 * size_t(nB) + 9);
}

void Simple::readFields(const std::string& dir)
{
    const int nC = m.nC, nB = m.nB;
    std::vector<PatchInfo> pinfo;
    for (auto& pp : hm.patches) if (!isNccPatch(pp.name)) pinfo.push_back(PatchInfo{pp.name, pp.kind == PatchKind::Wall ? "wall" : "patch", pp.size, pp.start});
    if (hm.periodic.on) for (const auto* side : {&hm.periodic.a, &hm.periodic.b}) pinfo.push_back(PatchInfo{side->name, "patch", side->size, 0});
    auto load = [&](Field& F, const std::string& name) {
        VolFieldData d = readVolField(dir + "/" + name, nC, pinfo, F.nComp);
        bcDicts[name] = d.patches;
        const int nc = F.nComp;
        std::vector<double> in(size_t(nc) * nC), b(size_t(nc) * nB, 0.0), ref(size_t(nc) * nB, 0.0);
        std::vector<int8_t> kd(nB);
        for (int i = 0; i < nC; ++i) for (int c = 0; c < nc; ++c) in[size_t(c) * nC + i] = d.internal[size_t(i) * nc + c];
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
    load(U, "U"); load(p, "p"); load(k, "k"); load(omega, "omega"); load(nut, "nut"); load(gam, "gammaInt");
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
        DM mm = m; const double* ui = U.in; const double* ub = U.b; double* ph = phi; const int nCc = nC, nBb = nB;
        forEach(m.nF, [=] __device__(long f) {
            if (f < mm.nI) {
                double s = 0.0; const int P = mm.own[f], N = mm.nei[f];
                for (int d = 0; d < 3; ++d) { const double a = ui[d * nCc + P], b = mm.sg(d, f) * ui[d * nCc + N]; s += mm.sf(d, f) * (mm.w[f] * (a - b) + b); }
                ph[f] = s;
            } else { const long j = f - mm.nI; ph[f] = mm.sf(0, f) * ub[j] + mm.sf(1, f) * ub[nBb + j] + mm.sf(2, f) * ub[2 * nBb + j]; }
        });
    }
}

// ===================================================================== turbulence helpers (device)
struct SST {
    double alphaK1, alphaK2, alphaOmega1, alphaOmega2, gamma1, gamma2, beta1, beta2, betaStar, a1, b1, c1, nu;
    __device__ double F2(double k, double om, double y) const
    {
        const double arg2 = fmin(fmax((2.0 / betaStar) * sqrt(k) / (om * y), 500.0 * nu / (y * y * om)), 100.0);
        return tanh(arg2 * arg2);
    }
    __device__ double F1(double k, double om, double y, double CD) const
    {
        const double CDp = fmax(CD, 1.0e-10);
        double arg1 = fmin(fmin(fmax((1.0 / betaStar) * sqrt(k) / (om * y), 500.0 * nu / (y * y * om)), (4 * alphaOmega2) * k / (CDp * (y * y))), 10.0);
        const double a2 = arg1 * arg1;
        const double f1 = tanh(a2 * a2);
        // kOmegaSSTGamma: max(F1, F3), F3 = exp(-pow(Ry/120, 8)), Ry = y*sqrt(k)/nu
        const double Ry = y * sqrt(k) / nu;
        const double F3 = exp(-pow(Ry / 120.0, 8.0));
        return fmax(f1, F3);
    }
};
__device__ inline double magSqrSymm(const double* t)  // 2*magSqr(symm(T)) helper input: tensor t[9]
{
    const double xx = t[0], yy = t[4], zz = t[8];
    const double xy = 0.5 * (t[1] + t[3]), xz = 0.5 * (t[2] + t[6]), yz = 0.5 * (t[5] + t[7]);
    return xx * xx + 2 * (xy * xy) + 2 * (xz * xz) + yy * yy + 2 * (yz * yz) + zz * zz;
}
__device__ inline double magSqrSkew(const double* t)
{
    double s = 0.0;
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) { const double a = 0.5 * (t[3 * i + j] - t[3 * j + i]); s += a * a; }
    return s;
}

void Simple::correctNutInitial()
{
    // kOmegaSST::correctNut(): nut = a1*k/max(a1*omega, b1*F23*sqrt(S2)), S2 = 2*magSqr(symm(grad(U)))
    gradField(U, gradU, gradUb);
    DM mm = m; SST s{cfg.alphaK1, cfg.alphaK2, cfg.alphaOmega1, cfg.alphaOmega2, cfg.gamma1, cfg.gamma2, cfg.beta1, cfg.beta2, cfg.betaStar, cfg.a1, cfg.b1, cfg.c1, cfg.nu};
    const int nC = m.nC, nB = m.nB;
    const double *gi = gradU, *gb = gradUb, *ki = k.in, *kb = k.b, *oi = omega.in, *ob = omega.b, *yi = yF.in, *ybb = yF.b;
    double *ni = nut.in, *nb = nut.b; const int8_t* nk = nut.kind;
    forEach(nC, [=] __device__(long c) {
        double t[9]; for (int q = 0; q < 9; ++q) t[q] = gi[size_t(q) * nC + c];
        const double S2v = 2 * magSqrSymm(t);
        ni[c] = s.a1 * ki[c] / fmax(s.a1 * oi[c], s.b1 * s.F2(ki[c], oi[c], yi[c]) * sqrt(S2v));
    });
    forEach(nB, [=] __device__(long j) {
        if (nk[j] == BC_NUTLOWRE) { nb[j] = 0.0; return; }
        double t[9]; for (int q = 0; q < 9; ++q) t[q] = gb[size_t(q) * nB + j];
        const double S2v = 2 * magSqrSymm(t);
        nb[j] = s.a1 * kb[j] / fmax(s.a1 * ob[j], s.b1 * s.F2(kb[j], ob[j], ybb[j]) * sqrt(S2v));
    });
}

// ===================================================================== SIMPLE iteration
bool Simple::converged() const
{
    if (cfg.residualControl.empty() || perf.first.empty()) return false;
    for (auto& [name, tol] : cfg.residualControl) {
        double r = -1;
        if (name == "U") { for (const char* c : {"Ux", "Uy", "Uz"}) if (perf.first.count(c)) r = std::max(r, perf.first.at(c).init); }
        else if (perf.first.count(name)) r = perf.first.at(name).init;
        if (r < 0 || r > tol) return false;
    }
    return true;
}

void Simple::iterateBody()
{
    // simple.loop(): storePrevIter for relaxed fields (p)
    pPrevIn.copyFrom(p.in); pPrevB.copyFrom(p.b);
    stage("S.start");
    momentumAndPressure();
    turbulence();
    stage("S.end");
}

// One SIMPLE iteration. After a warm-up iteration (lazy allocations, GAMG hierarchy builds) the whole
// iteration, including the solvers' convergence loops, is one CUDA graph: one launch, one host sync to
// read the solver performance. The graph depends on the GAMG agglomeration direction at its start
// (host state); the direction at its end is replayed with it.
void Simple::iterate()
{
    ++iter;
    if (cfg.transient) { timeStep(); return; }
    static const bool noGraph = getenv("GF_NOGRAPH") != nullptr;
    bool graphOk = !noGraph && !timing && !hook && !pressureSolve && nIterDone > 0;
    for (const SolverCtl* c : {&cfg.solU, &cfg.solP, &cfg.solK, &cfg.solOmega, &cfg.solGamma}) graphOk &= c->name != "PBiCGStab";
    if (!graphOk) { slotNames.clear(); iterateBody(); }
    else {
        auto it = iterGraphs.find(ofs.gamgForward);
        if (it == iterGraphs.end()) {
            const bool start = ofs.gamgForward;
            slotNames.clear();
            CK(cudaStreamBeginCapture(curStream(), cudaStreamCaptureModeRelaxed));
            iterateBody();
            cudaGraph_t g; CK(cudaStreamEndCapture(curStream(), &g));
            IterGraph ig; CK(cudaGraphInstantiate(&ig.exec, g, 0)); CK(cudaGraphDestroy(g));
            ig.endForward = ofs.gamgForward; ig.slotNames = slotNames;
            ofs.gamgForward = start;
            it = iterGraphs.emplace(start, std::move(ig)).first;
        }
        CK(cudaGraphLaunch(it->second.exec, curStream()));
        ofs.gamgForward = it->second.endForward; slotNames = it->second.slotNames;
    }
    ++nIterDone;
    readPerformance();
}
void Simple::readPerformance()
{
    // solver performance: one read-back per iteration
    perf = IterPerf{};
    std::vector<SolveState> h(slotNames.size());
    if (!h.empty()) { CK(cudaMemcpyAsync(h.data(), slots.p, h.size() * sizeof(SolveState), cudaMemcpyDeviceToHost, curStream())); CK(cudaStreamSynchronize(curStream())); }
    for (size_t i = 0; i < h.size(); ++i) {
        const Perf P{h[i].init, h[i].fin, h[i].iters};
        if (!perf.first.count(slotNames[i])) perf.first[slotNames[i]] = P;
        perf.all[slotNames[i]].push_back(P);
    }
}
Simple::~Simple() { for (auto& [k, g] : iterGraphs) cudaGraphExecDestroy(g.exec); }

#define TSTAGE(name) do { if (timing) { CK(cudaDeviceSynchronize()); auto t1 = std::chrono::steady_clock::now(); stageTime[name] += std::chrono::duration<double>(t1 - t0).count(); t0 = t1; } } while (0)

void Simple::momentumAndPressure()
{
    auto t0 = std::chrono::steady_clock::now();
    DM mm = m; const int nC = m.nC, nB = m.nB, nI = m.nI, nF = m.nF;
    const double O0 = cfg.Omega[0], O1 = cfg.Omega[1], O2 = cfg.Omega[2], x0 = cfg.origin[0], x1 = cfg.origin[1], x2 = cfg.origin[2];
    const double nu = cfg.nu;
    // ---- UEqn.H
    if (cfg.mrf) mrfCorrectBoundaryVelocity();
    // fvMatrix construction: U.boundaryField().updateCoeffs() (pressureInletOutletVelocity also evaluates)
    updateMixedVF(U);
    {
        FV v = view(U, m);
        forEach(nB, [=] __device__(long j) {
            if (v.kind[j] != BC_PIOV) return;
            const int P = mm.own[mm.nI + j]; double T[3][3], dq[3]; piovT(mm, mm.nI + int(j), v.vf[j], T, dq);
            const double u0 = v.I(0, P), u1 = v.I(1, P), u2 = v.I(2, P);
            for (int c = 0; c < 3; ++c) v.b[c * v.nB + j] = 0.0 + (T[c][0] * u0 + T[c][1] * u1 + T[c][2] * u2);
        });
    }
    stage("S.U_mrfbc");
    gradField(U, gradU, gradUb);  // grad(U) per gradSchemes
    stage("S.gradU");
    TSTAGE("U.grad");
    Matrix& M = MU; M.zero();
    // fvm::div(phi, U): bounded Gauss linearUpwind grad(U)
    {
        double* wts = wk1; const double* ph = phi;
        forEach(nI, [=] __device__(long f) { wts[f] = ph[f] >= 0 ? 1.0 : 0.0; });
        convectionUpwind(M, U, wts);
        // explicit correction: source -= V*surfaceIntegrate(phi*((Cf - C_up) & grad(U)_up))
        double* fc = fTmp; const double* g = gradU;
        forEach(nF, [=] __device__(long f) {
            if (f >= mm.nI) { for (int c = 0; c < 3; ++c) fc[c * mm.nF + f] = 0.0; return; }
            const int cu = ph[f] > 0 ? mm.own[f] : mm.nei[f];
            const bool nb = cu != mm.own[f];
            const double d0 = (nb ? mm.cfN(0, f) : mm.cfc(0, f)) - mm.cc(0, cu), d1 = (nb ? mm.cfN(1, f) : mm.cfc(1, f)) - mm.cc(1, cu), d2 = (nb ? mm.cfN(2, f) : mm.cfc(2, f)) - mm.cc(2, cu);
            for (int c = 0; c < 3; ++c) {
                const double corr = d0 * g[size_t(T9(0, c)) * nC + cu] + d1 * g[size_t(T9(1, c)) * nC + cu] + d2 * g[size_t(T9(2, c)) * nC + cu];
                fc[c * mm.nF + f] = ph[f] * corr * (nb ? mm.sg(c, f) : 1.0);   // owner frame
            }
        });
        double* src = M.source;
        forEach(nC, [=] __device__(long cell) {
            double s[3] = {0, 0, 0};
            for (int k2 = mm.cfs[cell]; k2 < mm.cfs[cell + 1]; ++k2) {
                const int f = mm.cf[k2]; const bool pl = f >= mm.nI || mm.own[f] == cell;
                for (int c = 0; c < 3; ++c) { if (pl) s[c] += fc[c * mm.nF + f]; else s[c] -= mm.sg(c, f) * fc[c * mm.nF + f]; }
            }
            for (int c = 0; c < 3; ++c) src[c * nC + cell] -= mm.V[cell] * (s[c] / mm.V[cell]);
        });
        if (cfg.boundedU) boundedSp(M);
    }
    if (cfg.transient) ddt(M, 3, U0, U00);
    // + MRF.DDt(U): source -= V*(Omega ^ U) in zone cells
    if (cfg.mrf) {
        double* src = M.source; const double* ui = U.in;
        forEach(nC, [=] __device__(long c) {
            if (!mm.zone[c]) return;
            const double u0 = ui[c], u1 = ui[nC + c], u2 = ui[2 * nC + c], V = mm.V[c];
            src[c] -= V * (O1 * u2 - O2 * u1); src[nC + c] -= V * (O2 * u0 - O0 * u2); src[2 * nC + c] -= V * (O0 * u1 - O1 * u0);
        });
    }
    // + divDevReff(U) = - fvc::div(nuEff*dev2(T(grad(U)))) - fvm::laplacian(nuEff, U)
    {
        double* gMSf = sTmp; const double* ni = nut.in; const double* nb = nut.b;
        forEach(nF, [=] __device__(long f) {
            double g;
            if (f < mm.nI) { const double P = ni[mm.own[f]] + nu, N = ni[mm.nei[f]] + nu; g = mm.w[f] * (P - N) + N; }
            else g = nb[f - mm.nI] + nu;
            gMSf[f] = g * mm.magSf[f];
        });
        laplacian(M, 0, U, gMSf, -1.0, false, gradU);
        // explicit stress divergence: source += V*fvc::div(nuEff*dev2(T(gradU)))
        double* fs = fTmp; const double* g = gradU; const double* gb = gradUb;
        forEach(nF, [=] __device__(long f) {
            // face tensor value of nuEff*dev2(T(gradU)), then Sf & tensor
            auto cellT = [&](int c, double* t) {
                double a[9]; for (int q = 0; q < 9; ++q) a[q] = g[size_t(q) * nC + c];
                const double nuE = ni[c] + nu;
                double tr = a[0] + a[4] + a[8];
                for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) t[3 * i + j] = nuE * (a[3 * j + i] - (i == j ? (2.0 / 3.0) * tr : 0.0));
            };
            double tf[9];
            if (f < mm.nI) {
                double tP[9], tN[9]; cellT(mm.own[f], tP); cellT(mm.nei[f], tN);
                for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) tN[3 * i + j] *= mm.sg(i, f) * mm.sg(j, f);
                for (int q = 0; q < 9; ++q) tf[q] = mm.w[f] * (tP[q] - tN[q]) + tN[q];
            } else {
                const long j = f - mm.nI; double a[9]; for (int q = 0; q < 9; ++q) a[q] = gb[size_t(q) * nB + j];
                const double nuE = nb[j] + nu; double tr = a[0] + a[4] + a[8];
                for (int i = 0; i < 3; ++i) for (int jj = 0; jj < 3; ++jj) tf[3 * i + jj] = nuE * (a[3 * jj + i] - (i == jj ? (2.0 / 3.0) * tr : 0.0));
            }
            for (int c = 0; c < 3; ++c) fs[c * mm.nF + f] = mm.sf(0, f) * tf[T9(0, c)] + mm.sf(1, f) * tf[T9(1, c)] + mm.sf(2, f) * tf[T9(2, c)];
        });
        double* src = M.source;
        forEach(nC, [=] __device__(long cell) {
            double s[3] = {0, 0, 0};
            for (int k2 = mm.cfs[cell]; k2 < mm.cfs[cell + 1]; ++k2) {
                const int f = mm.cf[k2]; const bool pl = f >= mm.nI || mm.own[f] == cell;
                for (int c = 0; c < 3; ++c) { if (pl) s[c] += fs[c * mm.nF + f]; else s[c] -= mm.sg(c, f) * fs[c * mm.nF + f]; }
            }
            for (int c = 0; c < 3; ++c) src[c * nC + cell] += mm.V[cell] * (s[c] / mm.V[cell]);
        });
    }
    stage("S.UEqn_raw");
    relax(M, U, cfg.transient && finalOuter ? cfg.relaxUFinal : cfg.relaxU);
    stage("S.UEqn");
    TSTAGE("U.assemble");
    // momentum predictor: solve(UEqn == -grad(p))
    {
        gradField(p, wk3, fTmp3);  // grad(p)
        MU2.diag.copyFrom(M.diag); MU2.upper.copyFrom(M.upper); MU2.lower.copyFrom(M.lower); MU2.source.copyFrom(M.source);
        MU2.ic.copyFrom(M.ic); MU2.bc.copyFrom(M.bc);
        double* src = MU2.source; const double* gp = wk3;
        forEach(nC, [=] __device__(long c) { for (int q = 0; q < 3; ++q) src[q * nC + c] += mm.V[c] * (-gp[size_t(q) * nC + c]); });
        stage("S.UEqn_gp");
        const char* names[3] = {"Ux", "Uy", "Uz"};
        if (!cfg.transient || cfg.momentumPredictor) {
            for (int c = 0; c < 3; ++c) solveMatrix(MU2, U, c, cfg.transient && finalOuter ? cfg.solUFinal : cfg.solU, false, names[c]);
            evaluateBCs(U);  // U.correctBoundaryConditions()
        }
    }
    stage("S.U_pred");
    TSTAGE("U.solve");
    // ---- pEqn.H (PIMPLE: nCorrectors times)
    const int nCorr = cfg.transient ? cfg.nCorr : 1;
    for (int corr = 0; corr < nCorr; ++corr) {
        // rAU = 1/A, A = (diag + cmptAv(ic))/V
        double* ra = rAU; const double* dg = M.diag; const double* ic = M.ic;
        forEach(nC, [=] __device__(long c) {
            double D = dg[c];
            for (int k2 = mm.cfs[c]; k2 < mm.cfs[c + 1]; ++k2) { const int f = mm.cf[k2]; if (f < mm.nI) continue; const int j = f - mm.nI;
                D += (ic[j] + ic[nB + j] + ic[2 * nB + j]) / 3.0; }
            ra[c] = 1.0 / (D / mm.V[c]);
        });
        // H = (boundaryDiagCmpt*psi + lduH(psi) + source + boundarySource)/V
        double* H = Hcell; const double* up = M.upper; const double* lo = M.lower; const double* src = M.source; const double* bc = M.bc; const double* ui = U.in;
        forEach(nC, [=] __device__(long c) {
            for (int q = 0; q < 3; ++q) {
                double bd = 0.0;
                for (int k2 = mm.cfs[c]; k2 < mm.cfs[c + 1]; ++k2) { const int f = mm.cf[k2]; if (f >= mm.nI) bd += ic[q * nB + f - mm.nI]; }
                bd = -bd;
                for (int k2 = mm.cfs[c]; k2 < mm.cfs[c + 1]; ++k2) { const int f = mm.cf[k2]; if (f >= mm.nI) { const int j = f - mm.nI; bd += (ic[j] + ic[nB + j] + ic[2 * nB + j]) / 3.0; } }
                double h = bd * ui[q * nC + c];
                double lh = 0.0;
                for (int k2 = mm.cfs[c]; k2 < mm.cfs[c + 1]; ++k2) {
                    const int f = mm.cf[k2]; if (f >= mm.nI) continue;
                    if (mm.own[f] == c) lh -= up[f] * (mm.sg(q, f) * ui[q * nC + mm.nei[f]]); else lh -= lo[f] * (mm.sg(q, f) * ui[q * nC + mm.own[f]]);
                }
                h += lh + src[q * nC + c];
                for (int k2 = mm.cfs[c]; k2 < mm.cfs[c + 1]; ++k2) { const int f = mm.cf[k2]; if (f >= mm.nI) h += bc[q * nB + f - mm.nI]; }
                H[q * nC + c] = h / mm.V[c];
            }
        });
        stage("S.H");
        // HbyA = rAU*H ; boundary: rAU_P*H_P, except non-assignable (fixed) U patches: U_b
        double* hb = HbyA; double* hbb = HbyAb; const double* ub = U.b; const int8_t* uk = U.kind;
        forEach(nC, [=] __device__(long c) { for (int q = 0; q < 3; ++q) hb[q * nC + c] = ra[c] * H[q * nC + c]; });
        forEach(nB, [=] __device__(long j) {
            const int P = mm.own[mm.nI + j];
            for (int q = 0; q < 3; ++q) hbb[q * nB + j] = (fixedLike(uk[j]) || uk[j] == BC_SLIPMOVE) ? ub[q * nB + j] : (1.0 / (1.0 / ra[P])) * H[q * nC + P];
        });
        stage("S.HbyA");
        // phiHbyA = flux(HbyA), MRF.makeRelative
        double* ph2 = phiHbyA;
        forEach(nF, [=] __device__(long f) {
            double s;
            if (f < mm.nI) {
                const int P = mm.own[f], N = mm.nei[f]; s = 0.0;
                for (int d = 0; d < 3; ++d) { const double a = hb[d * nC + P], b = mm.sg(d, f) * hb[d * nC + N]; s += mm.sf(d, f) * (mm.w[f] * (a - b) + b); }
            } else { const long j = f - mm.nI; s = mm.sf(0, f) * hbb[j] + mm.sf(1, f) * hbb[nB + j] + mm.sf(2, f) * hbb[2 * nB + j]; }
            ph2[f] = s;
        });
        stage("S.phiHbyA_abs");
        if (cfg.transient) {
            // + MRF.zeroFilter(interpolate(rAU)*fvc::ddtCorr(U, phi))
            const double* dd = ddtFlux; const bool mrf = cfg.mrf;
            forEach(nF, [=] __device__(long f) {
                if (mrf && mm.mrfFace[f] != 0) return;
                double r;
                if (f < mm.nI) { const double P = ra[mm.own[f]], N = ra[mm.nei[f]]; r = mm.w[f] * (P - N) + N; }
                else r = ra[mm.own[f]];
                ph2[f] += r * dd[f];
            });
        }
        if (cfg.mrf) forEach(nF, [=] __device__(long f) {
            if (mm.mrfFace[f] != 1) return;
            if (f >= mm.nI) { ph2[f] = 0.0; return; }
            const double r0 = mm.cfc(0, f) - x0, r1 = mm.cfc(1, f) - x1, r2 = mm.cfc(2, f) - x2;
            const double w0 = O1 * r2 - O2 * r1, w1 = O2 * r0 - O0 * r2, w2 = O0 * r1 - O1 * r0;
            ph2[f] -= w0 * mm.sf(0, f) + w1 * mm.sf(1, f) + w2 * mm.sf(2, f);
        });
        stage("S.phiHbyA");
        // SIMPLEC (simple.consistent()): rAtU = 1/(1/rAU - H1);
        //   phiHbyA += interpolate(rAtU - rAU)*snGrad(p)*magSf;  HbyA -= (rAU - rAtU)*grad(p)
        // H1 = -sum(off-diagonals)/V of the relaxed momentum matrix. p is unchanged since the momentum predictor,
        // so wk3 still holds grad(p) (Gauss linear).
        const bool simplec = cfg.consistent;
        const bool of13 = cfg.moving;   // OpenFOAM-13: rAtU = 1/max(1/rAU - H1, 0.1/rAU)
        double* rt = rAtU; double* h1 = H1c;
        if (simplec) {
            forEach(nC, [=] __device__(long c) {
                double s = 0.0;
                for (int k2 = mm.cfs[c]; k2 < mm.cfs[c + 1]; ++k2) {
                    const int f = mm.cf[k2]; if (f >= mm.nI) continue;
                    s -= (mm.own[f] == c) ? up[f] : lo[f];
                }
                h1[c] = s / mm.V[c];
                if (of13) h1[c] = fmin(h1[c], 0.9 / ra[c]);     // the same limit, applied to H1
                rt[c] = 1.0 / (1.0 / ra[c] - h1[c]);
            });
            stage("S.rAtU");
            {
                const double* gp0 = wk3; const double* pin = p.in; FV pv = view(p, m); const double lc = cfg.snGradLimit;
                forEach(nF, [=] __device__(long f) {
                    double sg, d;
                    if (f < mm.nI) {
                        const int P = mm.own[f], N = mm.nei[f];
                        const double un = mm.ndc[f] * (pin[N] - pin[P]);   // uncorrected snGrad (nonOrthDeltaCoeffs)
                        double corr = 0.0;
                        for (int dd = 0; dd < 3; ++dd) { const double gN = mm.sg(dd, f) * gp0[dd * nC + N]; corr += mm.cv[dd * mm.nF + f] * (mm.w[f] * (gp0[dd * nC + P] - gN) + gN); }
                        const double lim = lc < 0 ? 1.0 : fmin(lc * fabs(un) / ((1 - lc) * fabs(corr) + SMALL), 1.0);
                        sg = un + lim * corr;
                        const double dP = rt[P] - ra[P], dN = rt[N] - ra[N];
                        d = mm.w[f] * (dP - dN) + dN;
                    } else {
                        const int j = int(f) - mm.nI, P = mm.own[f];
                        sg = bcSnGrad(mm, pv, 0, j);
                        const double rAUb = 1.0 / (1.0 / ra[P]);
                        d = 1.0 / (1.0 / rAUb - h1[P]) - rAUb;       // boundary rAtU_b - rAU_b (both extrapolated)
                    }
                    ph2[f] += d * sg * mm.magSf[f];
                });
                forEach(nC, [=] __device__(long c) { const double dr = ra[c] - rt[c]; for (int q = 0; q < 3; ++q) hb[q * nC + c] -= dr * gp0[size_t(q) * nC + c]; });
            }
            stage("S.simplec");
        }
        const double* rq = simplec ? rt : ra;   // the diffusivity of the pressure equation and the velocity corrector
        TSTAGE("p.HbyA");
        // p boundary update (fvMatrix construction): totalPressure p0 - 0.5*neg(phi)*|U_b|^2
        auto updateP = [&]() {
            double* pb = p.b; const double* pr = p.ref; const int8_t* pk = p.kind; const double* ph = phi; const double* ubb = U.b;
            forEach(nB, [=] __device__(long j) {
                if (pk[j] != BC_TOTALP) return;
                const double u0 = ubb[j], u1 = ubb[nB + j], u2 = ubb[2 * nB + j];
                pb[j] = pr[j] - 0.5 * (ph[nI + j] < 0 ? 1.0 : 0.0) * (u0 * u0 + u1 * u1 + u2 * u2);
            });
        };
        // gammaMagSf for laplacian(rAU, p): interpolate(rAU) (boundary rAU_b = 1/A_P)
        double* gMSf = sTmp;
        forEach(nF, [=] __device__(long f) {
            double g;
            if (f < mm.nI) { const double P = rq[mm.own[f]], N = rq[mm.nei[f]]; g = mm.w[f] * (P - N) + N; }
            else if (simplec) { const int P = mm.own[f]; g = 1.0 / (1.0 / (1.0 / (1.0 / ra[P])) - h1[P]); }   // rAtU_b
            else g = 1.0 / (1.0 / ra[mm.own[f]]);
            gMSf[f] = g * mm.magSf[f];
        });
        // div(phiHbyA)
        surfaceIntegrate(phiHbyA, wk4);
        for (int nc = 0; nc <= cfg.nNonOrth; ++nc) {
            if (nc == 0) stage("S.p_bc");  // (reference dump is taken before the totalPressure update)
            updateP();
            gradField(p, wk3, fTmp3);  // grad(p) for the correction
            Mp.zero();
            laplacian(Mp, 0, p, gMSf, 1.0, true, wk3);
            double* srcp = Mp.source; const double* dv = wk4;
            forEach(nC, [=] __device__(long c) { srcp[c] += mm.V[c] * dv[c]; });
            stage(("S.pEqn" + std::to_string(nc)).c_str());
            // Non-orthogonal corrections change the explicit source, not the
            // Laplacian coefficients: rAU, phi and boundary value fractions are
            // fixed throughout this loop. Reuse matrix-dependent factors;
            // GAMG still advances its alternating agglomeration direction.
            const bool finalP = cfg.transient && finalOuter && corr == nCorr - 1 && nc == cfg.nNonOrth;
            solveMatrix(Mp, p, 0, finalP ? cfg.solPFinal : cfg.solP, true, "p", nc > 0 && !finalP);
            evaluateBCs(p);
            stage(("S.p" + std::to_string(nc)).c_str());
            if (nc == cfg.nNonOrth) {
                // phi = phiHbyA - pEqn.flux()
                const double *pu = Mp.upper, *pi = p.in, *pic = Mp.ic, *pbc = Mp.bc, *ffc = Mp.ffc; double* ph = phi;
                forEach(nF, [=] __device__(long f) {
                    double fl;
                    if (f < mm.nI) fl = pu[f] * pi[mm.nei[f]] - pu[f] * pi[mm.own[f]] + ffc[f];
                    else { const long j = f - mm.nI; fl = pic[j] * pi[mm.own[f]] - pbc[j]; }
                    ph[f] = ph2[f] - fl;
                });
            }
        }
        stage("S.phi");
        TSTAGE("p.solve");
        // p.relax()
        {
            double *pi = p.in, *pb = p.b; const double *qi = pPrevIn, *qb = pPrevB; const double a = cfg.transient && finalOuter ? cfg.relaxPFinal : cfg.relaxP;
            forEach(nC, [=] __device__(long c) { pi[c] = qi[c] + a * (pi[c] - qi[c]); });
            forEach(nB, [=] __device__(long j) { pb[j] = qb[j] + a * (pb[j] - qb[j]); });
        }
        stage("S.p_relaxed");
        // U = HbyA - rAU*grad(p); U.correctBoundaryConditions() (updateCoeffs with the new phi)
        gradField(p, wk3, fTmp3);
        stage("S.gradp");
        {
            double* ui2 = U.in; const double* gp = wk3;
            forEach(nC, [=] __device__(long c) { for (int q = 0; q < 3; ++q) ui2[q * nC + c] = hb[q * nC + c] - rq[c] * gp[size_t(q) * nC + c]; });
        }
        updateMixedVF(U); evaluateBCs(U);
        // moving mesh: the pressure equation works on the absolute flux. fvc::correctUf, then fvc::makeRelative
        if (cfg.moving) {
            makeFaceVelocity();
            double* ph = phi; const double* mf = meshPhi;
            forEach(nF, [=] __device__(long f) { ph[f] -= mf[f]; });
        }
        stage("S.U");
        TSTAGE("p.correct");
    }
}

void Simple::turbulence()
{
    auto t0 = std::chrono::steady_clock::now();
    DM mm = m; const int nC = m.nC, nB = m.nB, nI = m.nI, nF = m.nF;
    const double O0 = cfg.Omega[0], O1 = cfg.Omega[1], O2 = cfg.Omega[2], x0 = cfg.origin[0], x1 = cfg.origin[1], x2 = cfg.origin[2];
    const double nu = cfg.nu;
    SST s{cfg.alphaK1, cfg.alphaK2, cfg.alphaOmega1, cfg.alphaOmega2, cfg.gamma1, cfg.gamma2, cfg.beta1, cfg.beta2, cfg.betaStar, cfg.a1, cfg.b1, cfg.c1, nu};
    stage("T.start");
    // divU = fvc::div(fvc::absolute(phi, U)): absolute() only adds mesh motion, not MRF
    if (cfg.moving) {
        double* a = fTmp; const double *ph = phi, *mf = meshPhi;
        forEach(nF, [=] __device__(long f) { a[f] = ph[f] + mf[f]; });
        surfaceIntegrate(a, divU);
    } else surfaceIntegrate(phi, divU);
    stage("T.divU");
    // grad(U), S2, GbyNu0, G = nut*GbyNu0
    gradField(U, tGradU, tGradUb);
    {
        const double *g = tGradU, *gb = tGradUb, *ni = nut.in; double *s2 = S2, *s2b = S2b, *gn = GbyNu0, *Gp = G;
        forEach(nC, [=] __device__(long c) {
            double t[9]; for (int q = 0; q < 9; ++q) t[q] = g[size_t(q) * nC + c];
            s2[c] = 2 * magSqrSymm(t);
            const double tr = t[0] + t[4] + t[8];
            double sum = 0.0;  // gradU && devTwoSymm(gradU)
            for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
                const double dts = (t[3 * i + j] + t[3 * j + i]) - (i == j ? (2.0 / 3.0) * tr : 0.0);
                sum += t[3 * i + j] * dts;
            }
            gn[c] = sum; Gp[c] = ni[c] * sum;
        });
        forEach(nB, [=] __device__(long j) { double t[9]; for (int q = 0; q < 9; ++q) t[q] = gb[size_t(q) * nB + j]; s2b[j] = 2 * magSqrSymm(t); });
    }
    stage("T.G_pre");
    TSTAGE("T.grad");
    // omega.boundaryFieldRef().updateCoeffs(): omegaWallFunction (G and omega in wall cells), inletOutlet valueFraction
    updateMixedVF(omega);
    {
        const double Cmu25 = std::sqrt(std::sqrt(cfg.Cmu)), kap = cfg.kappa, b1w = cfg.wfBeta1, nB_ = cfg.blendN;
        double *G0 = wk1, *om0 = wk2;
        CK(cudaMemsetAsync(G0, 0, sizeof(double) * nC, curStream())); CK(cudaMemsetAsync(om0, 0, sizeof(double) * nC, curStream()));
        const double *ki = k.in, *nb = nut.b, *ui = U.in, *ub = U.b; const int8_t* okd = omega.kind;
        // per wall cell accumulation in face order (cells with several wall faces: sum in face order)
        forEach(nC, [=] __device__(long c) {
            double g0 = 0.0, o0 = 0.0; bool any = false;
            for (int k2 = mm.cfs[c]; k2 < mm.cfs[c + 1]; ++k2) {
                const int f = mm.cf[k2]; if (f < mm.nI) continue; const int j = f - mm.nI;
                if (okd[j] != BC_OMEGAWF) continue;
                any = true;
                const double y = mm.nwy[j], kc = ki[c], cw = mm.cornerW[j];
                const double omegaVis = 6.0 * nu / (b1w * (y * y));
                const double omegaLog = sqrt(kc) / (Cmu25 * kap * y);
                double ob;
                if (nB_ == 2.0) ob = sqrt(omegaVis * omegaVis + omegaLog * omegaLog);
                else ob = pow(pow(omegaVis, nB_) + pow(omegaLog, nB_), 1.0 / nB_);
                o0 += cw * ob;
                const double dcf = mm.dc[f];
                const double s0 = dcf * (ub[j] - ui[c]), s1 = dcf * (ub[nB + j] - ui[nC + c]), s2_ = dcf * (ub[2 * nB + j] - ui[2 * nC + c]);
                const double magGradUw = sqrt(s0 * s0 + s1 * s1 + s2_ * s2_);
                g0 += cw * (nb[j] + nu) * magGradUw * Cmu25 * sqrt(kc) / (kap * y);
            }
            if (any) { G0[c] = g0; om0[c] = o0; }
        });
        double *Gp = G, *oi = omega.in, *ob = omega.b;
        forEach(nC, [=] __device__(long c) {
            for (int k2 = mm.cfs[c]; k2 < mm.cfs[c + 1]; ++k2) { const int f = mm.cf[k2]; if (f >= mm.nI && okd[f - mm.nI] == BC_OMEGAWF) { Gp[c] = G0[c]; oi[c] = om0[c]; return; } }
        });
        forEach(nB, [=] __device__(long j) { if (okd[j] == BC_OMEGAWF) ob[j] = om0[mm.own[mm.nI + j]]; });
    }
    stage("T.G");
    // CDkOmega = 2*alphaOmega2*(grad(k) & grad(omega))/omega ; F1 ; F23
    {
        double *gk = wk3, *gkb = fTmp3, *go = wk4, *gob = sTmp;
        gradField(k, gk, gkb); gradField(omega, go, gob);
        const double *ki = k.in, *kb = k.b, *oi = omega.in, *ob = omega.b, *yi = yF.in, *ybb = yF.b;
        double *cd = CDk, *cdb = CDkb, *f1 = F1, *f1b = F1b, *f23 = F23, *f23b = F23b;
        forEach(nC, [=] __device__(long c) {
            const double dot = gk[c] * go[c] + gk[nC + c] * go[nC + c] + gk[2 * nC + c] * go[2 * nC + c];
            cd[c] = (2 * s.alphaOmega2) * dot / oi[c];
            f1[c] = s.F1(ki[c], oi[c], yi[c], cd[c]);
            f23[c] = s.F2(ki[c], oi[c], yi[c]);
        });
        forEach(nB, [=] __device__(long j) {
            const double dot = gkb[j] * gob[j] + gkb[nB + j] * gob[nB + j] + gkb[2 * nB + j] * gob[2 * nB + j];
            cdb[j] = (2 * s.alphaOmega2) * dot / ob[j];
            f1b[j] = s.F1(kb[j], ob[j], ybb[j], cdb[j]);
            f23b[j] = s.F2(kb[j], ob[j], ybb[j]);
        });
    }
    stage("T.F1");
    TSTAGE("T.prep");
    // ---- omega equation
    {
        // GbyNu = min(GbyNu0, (c1/a1)*betaStar*omega*max(a1*omega, b1*F23*sqrt(S2)))
        // (DES: omega production is not limited, kOmegaSSTDES::GbyNu)
        double* gn = GbyNu0; const double *oi = omega.in, *f23 = F23, *s2 = S2;
        if (!cfg.iddes) forEach(nC, [=] __device__(long c) { gn[c] = fmin(gn[c], ((s.c1 / s.a1) * s.betaStar) * oi[c] * fmax(s.a1 * oi[c], s.b1 * f23[c] * sqrt(s2[c]))); });
        stage("T.GbyNu");
        Matrix& M = Momega; M.zero();
        double* wts = wk1; const double* ph = phi;
        forEach(nI, [=] __device__(long f) { wts[f] = ph[f] >= 0 ? 1.0 : 0.0; });
        convectionUpwind(M, omega, wts);
        gradField(omega, wk3, fTmp3);    // grad(omega): linearUpwind correction and the laplacian below
        if (cfg.omegaLinearUpwind) linearUpwindCorrection(M, wk3);
        if (cfg.boundedOmega) boundedSp(M);
        // - laplacian(DomegaEff(F1), omega), DomegaEff = alphaOmega(F1)*nut + nu
        double* gMSf = sTmp; const double *f1 = F1, *f1b = F1b, *ni = nut.in, *nb = nut.b;
        forEach(nF, [=] __device__(long f) {
            auto D = [&](double F, double nt) { return (F * (s.alphaOmega1 - s.alphaOmega2) + s.alphaOmega2) * nt + nu; };
            double g;
            if (f < mm.nI) { const double P = D(f1[mm.own[f]], ni[mm.own[f]]), N = D(f1[mm.nei[f]], ni[mm.nei[f]]); g = mm.w[f] * (P - N) + N; }
            else g = D(f1b[f - mm.nI], nb[f - mm.nI]);
            gMSf[f] = g * mm.magSf[f];
        });
        laplacian(M, 0, omega, gMSf, -1.0, false, wk3);
        // sources
        double *dg = M.diag, *src = M.source; const double *dv = divU, *cdk = CDk; const double omInf = cfg.omegaInf;
        forEach(nC, [=] __device__(long c) {
            const double V = mm.V[c], F = f1[c];
            const double gam = F * (s.gamma1 - s.gamma2) + s.gamma2, bet = F * (s.beta1 - s.beta2) + s.beta2;
            const double om = oi[c];
            const double x = (2.0 / 3.0) * gam * dv[c];
            const double z = (F - 1.0) * cdk[c] / om;
            dg[c] += V * fmax(x, 0.0) + V * (bet * om) + V * fmax(z, 0.0);
            src[c] += V * (gam * gn[c]) - V * fmin(x, 0.0) * om - V * fmin(z, 0.0) * om + V * (bet * (omInf * omInf));
        });
        if (cfg.transient) ddt(M, 1, om0, om00);
        stage("T.omegaEqn_raw");
        relax(M, omega, cfg.transient && finalOuter ? cfg.relaxOmegaFinal : cfg.relaxOmega);
        // boundaryManipulate: setValues(wall cells, omega internal)
        {
            double *up = M.upper, *lo = M.lower, *ic = M.ic, *bc = M.bc; const int8_t* okd = omega.kind; double* cons = wk2;
            forEach(nC, [=] __device__(long c) {
                bool wc = false;
                for (int k2 = mm.cfs[c]; k2 < mm.cfs[c + 1]; ++k2) { const int f = mm.cf[k2]; if (f >= mm.nI && okd[f - mm.nI] == BC_OMEGAWF) wc = true; }
                cons[c] = wc ? 1.0 : 0.0;
            });
            forEach(nC, [=] __device__(long c) {
                double s_ = 0.0;
                for (int k2 = mm.cfs[c]; k2 < mm.cfs[c + 1]; ++k2) {
                    const int f = mm.cf[k2]; if (f >= mm.nI) continue;
                    const bool isOwn = mm.own[f] == c; const int o = isOwn ? mm.nei[f] : mm.own[f];
                    if (cons[o] != 0.0) s_ += (isOwn ? up[f] : lo[f]) * oi[o];
                }
                src[c] -= s_;
            });
            forEach(nI, [=] __device__(long f) { if (cons[mm.own[f]] != 0.0 || cons[mm.nei[f]] != 0.0) { up[f] = 0.0; lo[f] = 0.0; } });
            forEach(nB, [=] __device__(long j) { if (cons[mm.own[mm.nI + j]] != 0.0) { ic[j] = 0.0; bc[j] = 0.0; } });
            forEach(nC, [=] __device__(long c) { if (cons[c] != 0.0) src[c] = oi[c] * dg[c]; });
        }
        stage("T.omegaEqn");
        solveMatrix(M, omega, 0, cfg.transient && finalOuter ? cfg.solOmegaFinal : cfg.solOmega, false, "omega");
        evaluateBCs(omega);
        stage("T.omega_solved");
        bound(omega, cfg.omegaMin);
        stage("T.omega");
    }
    TSTAGE("T.omega");
    // ---- k equation
    {
        // kLowReWallFunction::updateCoeffs + inletOutlet valueFraction (fvMatrix construction)
        updateMixedVF(k);
        {
            const double Cmu25 = std::sqrt(std::sqrt(cfg.Cmu)), kap = cfg.kappa;
            double ypl = 11; for (int i = 0; i < 10; ++i) ypl = std::log(std::max(cfg.E * ypl, 1.0)) / kap;
            const double yPlusLam = ypl, Ceps2 = cfg.kCeps2, Ck_ = cfg.kCk, Bk = cfg.kBk, C = cfg.kC;
            double* kb = k.b; const double* ki = k.in; const int8_t* kk = k.kind;
            forEach(nB, [=] __device__(long j) {
                if (kk[j] != BC_KLOWRE) return;
                const double uTau = Cmu25 * sqrt(ki[mm.own[mm.nI + j]]);
                const double yPlus = uTau * mm.nwy[j] / nu;
                double kw;
                if (yPlus > yPlusLam) kw = Ck_ / kap * log(yPlus) + Bk;
                else { const double Cf = 1.0 / ((yPlus + C) * (yPlus + C)) + 2.0 * yPlus / (C * C * C) - 1.0 / (C * C); kw = 2400.0 / (Ceps2 * Ceps2) * Cf; }
                kw *= uTau * uTau;
                kb[j] = fmax(kw, SMALL);
            });
        }
        Matrix& M = Mk; M.zero();
        double* wts = wk1; const double* ph = phi;
        forEach(nI, [=] __device__(long f) { wts[f] = ph[f] >= 0 ? 1.0 : 0.0; });
        convectionUpwind(M, k, wts);
        gradField(k, wk3, fTmp3);        // grad(k): linearUpwind correction and the laplacian below
        if (cfg.kLinearUpwind) linearUpwindCorrection(M, wk3);
        if (cfg.boundedK) boundedSp(M);
        double* gMSf = sTmp; const double *f1 = F1, *f1b = F1b, *ni = nut.in, *nb = nut.b;
        forEach(nF, [=] __device__(long f) {
            auto D = [&](double F, double nt) { return (F * (s.alphaK1 - s.alphaK2) + s.alphaK2) * nt + nu; };
            double g;
            if (f < mm.nI) { const double P = D(f1[mm.own[f]], ni[mm.own[f]]), N = D(f1[mm.nei[f]], ni[mm.nei[f]]); g = mm.w[f] * (P - N) + N; }
            else g = D(f1b[f - mm.nI], nb[f - mm.nI]);
            gMSf[f] = g * mm.magSf[f];
        });
        laplacian(M, 0, k, gMSf, -1.0, false, wk3);
        double *dg = M.diag, *src = M.source; const double *dv = divU, *Gp = G, *ki = k.in, *oi = omega.in, *gi = gam.in, *pk = Pklim;
        const double bOK = cfg.betaStar * cfg.omegaInf * cfg.kInf;
        // k dissipation rate per unit k: betaStar*omega (RAS), sqrt(k)/lTilde (IDDES), kept in wk1
        double* dis = wk1;
        if (cfg.iddes) {
            const CaseConfig c_ = cfg;
            const double *g = tGradU, *hm_ = hmax, *dl = delta, *yi = yF.in; double* fdt_ = fdTilda;
            forEach(nC, [=] __device__(long c) {
                double mg2 = 0.0; for (int q = 0; q < 9; ++q) mg2 += g[size_t(q) * nC + c] * g[size_t(q) * nC + c];
                const double y = yi[c], ky = c_.kappaDES * y;
                const double den = fmax(sqrt(mg2), SMALL) * (ky * ky);
                const double rdt = fmin(ni[c] / den, 10.0), rdl = fmin(nu / den, 10.0);
                const double al = fmax(0.25 - y / hm_[c], -5.0), al2 = al * al;
                const double fB = fmin(2.0 * exp(-9.0 * al2), 1.0);
                const double fdt = 1.0 - tanh(pow(c_.Cdt1 * rdt, c_.Cdt2));
                const double fd = fmax(1.0 - fdt, fB);
                const double lRAS = sqrt(ki[c]) / (s.betaStar * oi[c]);
                const double CDES = f1[c] * (c_.CDESkom - c_.CDESkeps) + c_.CDESkeps;
                const double lLES = CDES * dl[c];
                double l;
                if (c_.fe) {
                    const double fe1 = 2.0 * exp((al >= 0 ? -11.09 : -9.0) * al2);
                    const double ct = c_.Ct * c_.Ct * rdt, cl = c_.Cl * c_.Cl * rdl;
                    const double fe2 = 1.0 - fmax(tanh(ct * ct * ct), tanh(pow(cl, 10.0)));
                    const double fe = fmax(fe1 - 1.0, 0.0) * fe2;
                    l = fd * (1.0 + fe) * lRAS + (1.0 - fd) * lLES;
                } else l = fd * lRAS + (1.0 - fd) * lLES;
                fdt_[c] = fd;
                dis[c] = sqrt(ki[c]) / fmax(l, SMALL);
            });
        } else {
            forEach(nC, [=] __device__(long c) { dis[c] = s.betaStar * oi[c]; });
        }
        forEach(nC, [=] __device__(long c) {
            const double V = mm.V[c];
            const double Pk = gi[c] * fmin(Gp[c], ((s.c1 * s.betaStar) * ki[c]) * oi[c]);
            const double x = (2.0 / 3.0) * dv[c];
            const double eps = fmax(gi[c], 0.1) * dis[c];
            dg[c] += V * fmax(x, 0.0) + V * eps;
            src[c] += V * Pk - V * fmin(x, 0.0) * ki[c] + V * bOK + V * pk[c];
        });
        if (cfg.transient) ddt(M, 1, k0, k00);
        stage("T.kEqn_raw");
        relax(M, k, cfg.transient && finalOuter ? cfg.relaxKFinal : cfg.relaxK);
        stage("T.kEqn");
        solveMatrix(M, k, 0, cfg.transient && finalOuter ? cfg.solKFinal : cfg.solK, false, "k");
        evaluateBCs(k);
        stage("T.k_solved");
        bound(k, cfg.kMin);
        stage("T.k");
    }
    TSTAGE("T.k");
    // ---- correctNut(S2) with old F23/S2 and new k, omega
    {
        const double *ki = k.in, *kb = k.b, *oi = omega.in, *ob = omega.b, *s2 = S2, *s2b = S2b;
        double *ni = nut.in, *nb = nut.b; const int8_t* nk = nut.kind;
        // F23() is re-evaluated with the new k, omega; S2 is the one from the start of correct()
        const double *yi = yF.in, *ybb = yF.b;
        forEach(nC, [=] __device__(long c) { ni[c] = s.a1 * ki[c] / fmax(s.a1 * oi[c], s.b1 * s.F2(ki[c], oi[c], yi[c]) * sqrt(s2[c])); });
        forEach(nB, [=] __device__(long j) { nb[j] = nk[j] == BC_NUTLOWRE ? 0.0 : s.a1 * kb[j] / fmax(s.a1 * ob[j], s.b1 * s.F2(kb[j], ob[j], ybb[j]) * sqrt(s2b[j])); });
    }
    stage("T.nut");
    gammaEquation();
    TSTAGE("T.gamma");
}

void Simple::gammaEquation()
{
    DM mm = m; const int nC = m.nC, nB = m.nB, nI = m.nI, nF = m.nF;
    const double O0 = cfg.Omega[0], O1 = cfg.Omega[1], O2 = cfg.Omega[2], x0 = cfg.origin[0], x1 = cfg.origin[1], x2 = cfg.origin[2];
    const double nu = cfg.nu;
    const CaseConfig c = cfg;
    // Urel (calculated patches): zone cells U - Omega ^ (C - origin), included boundary faces 0
    static Field urel, un;
    if (urel.in.n == 0) { urel.alloc(3, nC, nB); un.alloc(1, nC, nB); std::vector<int8_t> kd(nB, BC_CALC); urel.kind.upload(kd); un.kind.upload(kd); }
    {
        double *ri = urel.in, *rb = urel.b; const double *ui = U.in, *ub = U.b;
        forEach(nC, [=] __device__(long cc) {
            double u[3] = {ui[cc], ui[nC + cc], ui[2 * nC + cc]};
            if (mm.zone[cc]) {
                const double r0 = mm.cc(0, cc) - x0, r1 = mm.cc(1, cc) - x1, r2 = mm.cc(2, cc) - x2;
                u[0] -= O1 * r2 - O2 * r1; u[1] -= O2 * r0 - O0 * r2; u[2] -= O0 * r1 - O1 * r0;
            }
            for (int q = 0; q < 3; ++q) ri[q * nC + cc] = 1.0 * u[q];
        });
        forEach(nB, [=] __device__(long j) { const bool inc = mm.mrfFace[mm.nI + j] == 1; for (int q = 0; q < 3; ++q) rb[q * nB + j] = inc ? 0.0 : 1.0 * ub[q * nB + j]; });
    }
    stage("G.Urel");
    // grad(Urel) Gauss linear -> Omega, S
    urel.gs = un.gs = cfg.gradDefault;
    gradField(urel, wk1, fTmp3);
    {
        const double* g = wk1; double *vo = gVort, *sv = gS;
        forEach(nC, [=] __device__(long cc) {
            double t[9]; for (int q = 0; q < 9; ++q) t[q] = g[size_t(q) * nC + cc];
            vo[cc] = sqrt(2 * magSqrSkew(t)); sv[cc] = sqrt(2 * magSqrSymm(t));
        });
    }
    // n = grad(y)/max(|grad(y)|, SMALL); Un = n & Urel; dVdy = n & grad(Un)
    {
        double *gy = wk2, *gyb = fTmp;  // 3*nC, 3*nB
        gradField(yF, gy, gyb);
        forEach(nC, [=] __device__(long cc) { const double a = gy[cc], b = gy[nC + cc], d = gy[2 * nC + cc]; const double mg = fmax(sqrt(a * a + b * b + d * d), SMALL); gy[cc] = a / mg; gy[nC + cc] = b / mg; gy[2 * nC + cc] = d / mg; });
        forEach(nB, [=] __device__(long j) { const double a = gyb[j], b = gyb[nB + j], d = gyb[2 * nB + j]; const double mg = fmax(sqrt(a * a + b * b + d * d), SMALL); gyb[j] = a / mg; gyb[nB + j] = b / mg; gyb[2 * nB + j] = d / mg; });
        stage("G.n");
        double *ui = un.in, *ubb = un.b; const double *ri = urel.in, *rb = urel.b;
        forEach(nC, [=] __device__(long cc) { ui[cc] = gy[cc] * ri[cc] + gy[nC + cc] * ri[nC + cc] + gy[2 * nC + cc] * ri[2 * nC + cc]; });
        forEach(nB, [=] __device__(long j) { ubb[j] = gyb[j] * rb[j] + gyb[nB + j] * rb[nB + j] + gyb[2 * nB + j] * rb[2 * nB + j]; });
        double *gu = wk3, *gub = sTmp;
        gradField(un, gu, gub);
        double* dv = gdVdy;
        forEach(nC, [=] __device__(long cc) { dv[cc] = gy[cc] * gu[cc] + gy[nC + cc] * gu[nC + cc] + gy[2 * nC + cc] * gu[2 * nC + cc]; });
    }
    stage("G.dVdy");
    // onset functions -> Pc, Ec (cell arrays wk3: Pc, wk4: Ec), Rev kept in wk2
    {
        const double *ki = k.in, *oi = omega.in, *yi = yF.in, *S = gS, *Om = gVort, *dv = gdVdy;
        double *Pc = wk3, *Ec = wk4, *Rv = wk2;
        forEach(nC, [=] __device__(long cc) {
            const double y = yi[cc];
            const double lambda = fmax(fmin(-7.57e-3 * dv[cc] * (y * y) / nu + 0.0128, 1.0), -1.0);
            const double TuL = fmin(100 * sqrt(2.0 / 3.0 * ki[cc]) / (oi[cc] * y), 100.0);
            double f;
            if (lambda >= 0) f = fmin(1 + c.CPG1 * lambda, c.CPG1lim);
            else f = fmin(1 + c.CPG2 * lambda + c.CPG3 * fmin(lambda + 0.0681, 0.0), c.CPG2lim);
            const double FPG = fmax(f, 0.0);
            const double ReThetac = c.CTU1 + c.CTU2 * exp(-c.CTU3 * TuL * FPG);
            const double Rev = (y * y) * S[cc] / nu;
            const double RT = ki[cc] / (nu * oi[cc]);
            const double Fonset1 = Rev / (2.2 * ReThetac);
            const double Fonset2 = fmin(Fonset1, 2.0);
            const double r3 = RT / 3.5, Fonset3 = fmax(1 - r3 * r3 * r3, 0.0);
            const double Fonset = fmax(Fonset2 - Fonset3, 0.0);
            const double r2 = RT / 2.0, r4 = (r2 * r2) * (r2 * r2);
            const double Fturb = exp(-r4);
            Pc[cc] = c.Flength * S[cc] * Fonset;
            Ec[cc] = c.ca2 * Om[cc] * Fturb;
            Rv[cc] = Rev;
        });
    }
    // gammaInt equation
    {
        updateMixedVF(gam);
        Matrix& M = Mgam; M.zero();
        // limitedLinear 1 weights from grad(gammaInt) (Gauss linear)
        double *gg = wk1, *ggb = fTmp3;
        gradField(gam, gg, ggb);
        double* wts = sTmp + nF; const double *ph = phi, *gi = gam.in;
        forEach(nI, [=] __device__(long f) {
            const int P = mm.own[f], N = mm.nei[f];
            const double gradf = gi[N] - gi[P];
            const double d0 = mm.ccN(0, f) - mm.cc(0, P), d1 = mm.ccN(1, f) - mm.cc(1, P), d2 = mm.ccN(2, f) - mm.cc(2, P);
            const int cu = ph[f] > 0 ? P : N;
            const bool nb = cu == N;   // the neighbour's gradient turned into the owner frame
            const double gradcf = d0 * (nb ? mm.sg(0, f) : 1.0) * gg[cu] + d1 * (nb ? mm.sg(1, f) : 1.0) * gg[nC + cu] + d2 * (nb ? mm.sg(2, f) : 1.0) * gg[2 * nC + cu];
            double r;
            if (fabs(gradcf) >= 1000 * fabs(gradf)) r = 2 * 1000 * (gradcf >= 0 ? 1.0 : -1.0) * (gradf >= 0 ? 1.0 : -1.0) - 1;
            else r = 2 * (gradcf / gradf) - 1;
            const double lim = fmin(fmax(2.0 * r, 0.0), 1.0);
            wts[f] = lim * mm.w[f] + (1.0 - lim) * (ph[f] >= 0 ? 1.0 : 0.0);
        });
        convectionUpwind(M, gam, wts);
        if (cfg.boundedGamma) boundedSp(M);
        double* gMSf = sTmp; const double *ni = nut.in, *nb = nut.b; const double sg = c.sigmaGamma;
        forEach(nF, [=] __device__(long f) {
            double g;
            if (f < mm.nI) { const double P = nu + ni[mm.own[f]] / sg, N = nu + ni[mm.nei[f]] / sg; g = mm.w[f] * (P - N) + N; }
            else g = nu + nb[f - mm.nI] / sg;
            gMSf[f] = g * mm.magSf[f];
        });
        laplacian(M, 0, gam, gMSf, -1.0, false, gg);
        double *dg = M.diag, *src = M.source; const double *Pc = wk3, *Ec = wk4; const double ce2 = c.ce2;
        forEach(nC, [=] __device__(long cc) {
            const double V = mm.V[cc], g0 = gi[cc];
            src[cc] += V * (Pc[cc] * g0) + V * (Ec[cc] * g0);
            dg[cc] += V * (Pc[cc] * g0) + V * (ce2 * Ec[cc] * g0);
        });
        if (cfg.transient) ddt(M, 1, ga0, ga00);
        stage("G.gammaEqn_raw");
        relax(M, gam, cfg.transient && finalOuter ? cfg.relaxGammaFinal : cfg.relaxGamma);
        stage("G.gammaEqn");
        solveMatrix(M, gam, 0, cfg.transient && finalOuter ? cfg.solGammaFinal : cfg.solGamma, false, "gammaInt");
        evaluateBCs(gam);
        stage("G.gamma_solved");
        bound(gam, 0.0);
        double* gi2 = gam.in;
        forEach(nC, [=] __device__(long cc) { gi2[cc] = fmin(gi2[cc], 1.0); });
        evaluateBCs(gam);
        stage("G.gammaInt");
    }
    // Pklim
    {
        const double *gi = gam.in, *ni = nut.in, *S = gS, *Om = gVort, *Rv = wk2; double* pk = Pklim;
        forEach(nC, [=] __device__(long cc) {
            const double FonLim = fmin(fmax(Rv[cc] / (2.2 * c.ReThetacLim) - 1, 0.0), 3.0);
            pk[cc] = 5 * c.Ck * fmax(gi[cc] - 0.2, 0.0) * (1 - gi[cc]) * FonLim * fmax(3 * c.CSEP * nu - ni[cc], 0.0) * S[cc] * Om[cc];
        });
    }
    stage("G.Pklim");
}

// ===================================================================== forces / output
void Simple::forces(double Fp[3], double Fv[3], double Mp[3], double Mv[3])
{
    const int pid = hm.patchID(cfg.forcePatch);
    if (pid < 0) throw std::runtime_error("force patch not found");
    const Patch& pp = hm.patches[pid];
    gradField(U, wk1, fTmp3);  // boundary gradient values (grad(U) scheme)
    // Only the force patch is needed: gather its values on the device into one packed buffer (one copy, not one per
    // field and component). Per face: 9 gradU, p, nut, Sf (3), Cf (3).
    constexpr int STRIDE = 17;
    const int np = pp.size, bs = pp.bstart, nB = m.nB, nF = m.nF, nI = m.nI;
    static DArray<double> pack;
    pack.alloc(size_t(np) * STRIDE);
    double* gbp = fTmp3.p; const double *pbp = p.b.p, *nbp = nut.b.p, *sfp = dmesh.Sf.p, *cfp = dmesh.Cf.p;
    double* out = pack.p;
    forEach(np, [=] __device__(long i) {
        const long j = bs + i;
        double* o = out + i * STRIDE;
        for (int q = 0; q < 9; ++q) o[q] = gbp[size_t(q) * nB + j];
        o[9] = pbp[j]; o[10] = nbp[j];
        for (int c = 0; c < 3; ++c) { const size_t first = size_t(c) * nF + nI + j; o[11 + c] = sfp[first]; o[14 + c] = cfp[first]; }
    });
    std::vector<double> h(size_t(np) * STRIDE);
    CK(cudaMemcpy(h.data(), pack.p, sizeof(double) * h.size(), cudaMemcpyDeviceToHost));
    const double rho = cfg.rhoInf;
    for (int i = 0; i < 3; ++i) Fp[i] = Fv[i] = Mp[i] = Mv[i] = 0;
    for (int i = 0; i < pp.size; ++i) {
        const double* e = h.data() + size_t(i) * STRIDE;
        double Sf[3] = {e[11], e[12], e[13]};
        double r[3] = {e[14], e[15], e[16]};
        double fN[3], fT[3], t[9];
        for (int d = 0; d < 3; ++d) fN[d] = rho * Sf[d] * e[9];
        for (int q = 0; q < 9; ++q) t[q] = e[q];
        const double nuE = e[10] + cfg.nu, tr = t[0] + t[4] + t[8];
        double R_[9];  // devRhoReff = -rho*nuEff*dev(twoSymm(gradU))
        for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) R_[3 * a + b] = -rho * nuE * ((t[3 * a + b] + t[3 * b + a]) - (a == b ? (2.0 / 3.0) * tr : 0.0));
        for (int d = 0; d < 3; ++d) fT[d] = Sf[0] * R_[3 * 0 + d] + Sf[1] * R_[3 * 1 + d] + Sf[2] * R_[3 * 2 + d];
        for (int d = 0; d < 3; ++d) { Fp[d] += fN[d]; Fv[d] += fT[d]; }
        Mp[0] += r[1] * fN[2] - r[2] * fN[1]; Mp[1] += r[2] * fN[0] - r[0] * fN[2]; Mp[2] += r[0] * fN[1] - r[1] * fN[0];
        Mv[0] += r[1] * fT[2] - r[2] * fT[1]; Mv[1] += r[2] * fT[0] - r[0] * fT[2]; Mv[2] += r[0] * fT[1] - r[1] * fT[0];
    }
}

void Simple::write(const std::string& dir)
{
    std::filesystem::create_directories(dir);
    // output in the numbering of the case mesh
    const bool swap = sliding && sliding->relabelled(position);
    if (swap) relabel();
    std::vector<PatchInfo> pinfo;
    for (auto& pp : hm.patches) if (!isNccPatch(pp.name)) pinfo.push_back(PatchInfo{pp.name, pp.kind == PatchKind::Wall ? "wall" : "patch", pp.size, pp.start});
    const Periodic& per = hm.periodic;
    if (per.on) for (const auto* side : {&per.a, &per.b}) pinfo.push_back(PatchInfo{side->name, "patch", side->size, 0});
    // values on the periodic patches: those of the cell next to each face (they are zeroGradient in the case)
    auto periodicValues = [&](const std::vector<double>& iv, int nc, std::vector<std::vector<double>>& pv) {
        if (!per.on) return;
        std::vector<double> va(size_t(per.a.size) * nc), vb(size_t(per.b.size) * nc);
        for (const auto& q : per.pieces) {
            const int own = hm.owner[q.face], nei = hm.neighbour[q.face], ca = q.aOwner ? own : nei, cb = q.aOwner ? nei : own;
            for (int c = 0; c < nc; ++c) { va[size_t(q.ia) * nc + c] = iv[size_t(ca) * nc + c]; vb[size_t(q.ib) * nc + c] = iv[size_t(cb) * nc + c]; }
        }
        pv.push_back(std::move(va)); pv.push_back(std::move(vb));
    };
    auto out = [&](Field& F, const char* name, const char* cls, const char* dims) {
        auto in = F.in.download(), b = F.b.download(); const int nc = F.nComp, nC = m.nC, nB = m.nB;
        std::vector<double> iv(in.size()); for (int i = 0; i < nC; ++i) for (int c = 0; c < nc; ++c) iv[size_t(i) * nc + c] = in[size_t(c) * nC + i];
        std::vector<std::vector<double>> pv;
        for (auto& pp : hm.patches) { if (isNccPatch(pp.name)) continue; std::vector<double> v(size_t(pp.size) * nc); for (int i = 0; i < pp.size; ++i) for (int c = 0; c < nc; ++c) v[size_t(i) * nc + c] = b[size_t(c) * nB + pp.bstart + i]; pv.push_back(v); }
        periodicValues(iv, nc, pv);
        writeVolField(dir + "/" + name, name, cls, dims, nc, iv, pinfo, pv, bcDicts.count(name) ? &bcDicts.at(name) : nullptr);
    };
    out(U, "U", "volVectorField", "[0 1 -1 0 0 0 0]"); out(p, "p", "volScalarField", "[0 2 -2 0 0 0 0]");
    out(k, "k", "volScalarField", "[0 2 -2 0 0 0 0]"); out(omega, "omega", "volScalarField", "[0 0 -1 0 0 0 0]");
    out(nut, "nut", "volScalarField", "[0 2 -1 0 0 0 0]"); out(gam, "gammaInt", "volScalarField", "[0 0 0 0 0 0 0]");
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
