// case_config.cpp: reads and validates the case dictionaries; anything the twin does not implement is an error.
#include "case_config.hpp"
#include "case_dict.hpp"

#include <filesystem>

namespace gf {

static std::string norm(const Entry* e) { return e ? e->text() : "<missing>"; }

static SolverCtl readCtl(const Dict& solvers, const std::string& field)
{
    const Entry* e = solvers.find(field);
    if (!e || !e->isDict()) throw std::runtime_error("no solver entry for " + field);
    return parseSolverCtl(*e->dict);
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
            const auto ax = r.vec("axis");
            const double om = r.find("rpm") ? r.scalar("rpm") * PI / 30.0 : r.scalar("omega");
            c.Omega = angularVelocity(ax, om);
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
            const auto ax = z.vec("axis");
            c.Omega = angularVelocity(ax, z.scalar("omega"));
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
        else if (model == "kOmegaSST") c.transition = false;
        else if (model != "kOmegaSSTGamma" && model != "kOmegaSSTGammaDump") throw std::runtime_error("RASModel must be kOmegaSST or kOmegaSSTGamma, got " + model);
        c.kMin = ras.scalarOr("kMin", SMALL); c.omegaMin = ras.scalarOr("omegaMin", SMALL);
        const Entry* ce = ras.find(c.iddes ? "kOmegaSSTGammaIDDESCoeffs" : c.transition ? "kOmegaSSTGammaCoeffs" : "kOmegaSSTCoeffs");
        if (ce && ce->isDict()) {
            const Dict& d = *ce->dict;
            auto rd = [&](const char* k, double& v) { if (d.find(k)) v = d.scalar(k); };
            rd("alphaK1", c.alphaK1); rd("alphaK2", c.alphaK2); rd("alphaOmega1", c.alphaOmega1); rd("alphaOmega2", c.alphaOmega2);
            rd("gamma1", c.gamma1); rd("gamma2", c.gamma2); rd("beta1", c.beta1); rd("beta2", c.beta2); rd("betaStar", c.betaStar);
            rd("a1", c.a1); rd("b1", c.b1); rd("c1", c.c1);
            if (d.find("F3") && d.word("F3") != "no" && d.word("F3") != "false" && d.word("F3") != "off") throw std::runtime_error("F3 yes not supported");
            c.decayControl = switchOr(d, "decayControl", c.decayControl);
            if (c.decayControl) { c.kInf = d.scalar("kInf"); c.omegaInf = d.scalar("omegaInf"); }
            rd("Flength", c.Flength); rd("ca2", c.ca2); rd("ce2", c.ce2); rd("sigmaGamma", c.sigmaGamma);
            rd("CTU1", c.CTU1); rd("CTU2", c.CTU2); rd("CTU3", c.CTU3); rd("CPG1", c.CPG1); rd("CPG1lim", c.CPG1lim);
            rd("CPG2", c.CPG2); rd("CPG2lim", c.CPG2lim); rd("CPG3", c.CPG3); rd("Ck", c.Ck); rd("CSEP", c.CSEP); rd("ReThetacLim", c.ReThetacLim);
            if (c.iddes) {
                rd("CDESkom", c.CDESkom); rd("CDESkeps", c.CDESkeps); rd("Cdt1", c.Cdt1); rd("Cdt2", c.Cdt2);
                rd("Cl", c.Cl); rd("Ct", c.Ct); rd("kappa", c.kappaDES);
                c.fe = switchOr(d, "fe", c.fe);
                if (switchOr(d, "useSigma", false)) throw std::runtime_error("useSigma yes not supported");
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
        else if (ddtName.rfind("BDF2OPT", 0) == 0) {
            c.transient = c.backward = c.bdf2opt = true;
            const std::string rest = ddtName.substr(7);
            if (!rest.empty()) {
                size_t used = 0;
                try { c.bdf2optTheta = std::stod(rest, &used); } catch (...) { used = 0; }
                if (used == 0 || rest.find_first_not_of(" \t", used) != std::string::npos) throw std::runtime_error("ddt scheme '" + ddtName + "': expected 'BDF2OPT [theta]'");
            }
            if (c.bdf2optTheta < 0 || c.bdf2optTheta > 1) throw std::runtime_error("BDF2OPT theta must be in [0,1]");
        }
        else if (ddtName != "steadyState") throw std::runtime_error("unsupported ddt scheme '" + ddtName + "' (supported: steadyState, Euler, backward, BDF2OPT [theta])");
        if (c.iddes && !c.transient) throw std::runtime_error("kOmegaSSTGammaIDDES needs a transient ddt scheme (Euler or backward)");
        if (c.moving && !c.transient) throw std::runtime_error("a moving mesh needs a transient ddt scheme (Euler or backward)");
        // gradient schemes: Gauss linear | leastSquares | cellLimited Gauss linear 1 | cellLimited leastSquares 1
        const Dict& gsd = s.sub("gradSchemes");
        c.gradDefault = parseGradScheme(norm(gsd.find("default")), "gradSchemes/default");
        auto gradFor = [&](const char* key, const GradSpec& dflt) { const Entry* e = gsd.find(key); return e ? parseGradScheme(norm(e), std::string("gradSchemes/") + key) : dflt; };
        c.gradP = gradFor("grad(p)", c.gradDefault); c.gradU = gradFor("grad(U)", c.gradDefault);
        c.gradK = gradFor("grad(k)", c.gradDefault); c.gradOmega = gradFor("grad(omega)", c.gradDefault); c.gradGamma = gradFor("grad(gammaInt)", c.gradDefault);
        // "bounded" is optional on every convection scheme
        auto conv = [&](const char* key, bool& bounded) {
            std::string got = norm(s.sub("divSchemes").find(key));
            bounded = got.rfind("bounded ", 0) == 0;
            return bounded ? got.substr(8) : got;
        };
        const std::string divU = conv("div(phi,U)", c.boundedU);
        if (divU == "Gauss LUST grad(U)") c.lustU = true;
        else if (divU != "Gauss linearUpwind grad(U)") throw std::runtime_error("unsupported scheme divSchemes/div(phi,U): '" + divU + "' (supported: 'bounded Gauss linearUpwind grad(U)', 'bounded Gauss LUST grad(U)')");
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
        if (c.transition && conv("div(phi,gammaInt)", c.boundedGamma) != "Gauss limitedLinear 1") throw std::runtime_error("div(phi,gammaInt) must be [bounded] Gauss limitedLinear 1");
        need("divSchemes", "div((nuEff*dev2(T(grad(U)))))", "Gauss linear");
        need("interpolationSchemes", "default", "linear");
        // non-orthogonal correction: "corrected" (unlimited, snGradLimit < 0), "limited corrected X" or "limited X" (0 <= X <= 1);
        // the laplacian scheme and the default snGrad scheme must agree
        std::string lap = norm(s.sub("laplacianSchemes").find("default")), sn = norm(s.sub("snGradSchemes").find("default"));
        if (lap.rfind("Gauss linear ", 0) != 0) throw std::runtime_error("unsupported laplacian scheme " + lap + " (supported: Gauss linear <snGrad scheme>)");
        const double l1 = parseSnGradLimit(lap.substr(13), "laplacian", false), l2 = parseSnGradLimit(sn, "snGrad", false);
        if (l1 != l2) throw std::runtime_error("laplacian and snGrad schemes differ");
        c.snGradLimit = l1;
        if (s.find("wallDist") && s.sub("wallDist").word("method") != "meshWave") throw std::runtime_error("wallDist must be meshWave");
    }
    // fvSolution
    {
        Dict s = parseDictFile(caseDir + "/system/fvSolution");
        const Dict& sol = s.sub("solvers");
        c.solP = readCtl(sol, "p"); c.solU = readCtl(sol, "U"); c.solK = readCtl(sol, "k");
        c.solOmega = readCtl(sol, "omega"); if (c.transition) c.solGamma = readCtl(sol, "gammaInt");
        const Dict& simple = s.sub(c.transient ? "PIMPLE" : "SIMPLE");
        if (c.transient) {
            c.nOuter = int(simple.scalarOr("nOuterCorrectors", 1)); c.nCorr = int(simple.scalarOr("nCorrectors", 1));
            c.momentumPredictor = switchOr(simple, "momentumPredictor", true); c.turbOnFinalOnly = switchOr(simple, "turbOnFinalIterOnly", true);
            c.correctPhi = switchOr(simple, "correctPhi", true);
            if (c.nOuter < 1 || c.nCorr < 1) throw std::runtime_error("PIMPLE: nOuterCorrectors and nCorrectors must be >= 1");
        }
        c.nNonOrth = int(simple.scalarOr("nNonOrthogonalCorrectors", 0));
        c.consistent = switchOr(simple, "consistent", c.consistent);
        if (!c.transient && simple.find("residualControl")) for (auto& [k, e] : simple.sub("residualControl").entries) c.residualControl[k] = norm(&e).empty() ? 0 : std::stod(norm(&e));
        auto finalCtl = [&](const char* name, const SolverCtl& base) { return sol.find(name) ? readCtl(sol, name) : base; };
        c.solPFinal = finalCtl("pFinal", c.solP); c.solUFinal = finalCtl("UFinal", c.solU); c.solKFinal = finalCtl("kFinal", c.solK);
        c.solOmegaFinal = finalCtl("omegaFinal", c.solOmega); c.solGammaFinal = finalCtl("gammaIntFinal", c.solGamma);
        c.solPcorr = finalCtl("pcorr", c.solPFinal);
        // transient: an equation without a relaxation entry is not relaxed (fvMatrix::relax()), except in the final outer corrector,
        // where the factor is then 1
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
        if (d.find("functions")) for (auto& [name, e] : d.sub("functions").entries) {
            if (!e.isDict()) continue;
            const Dict& f = *e.dict;
            const std::string type = f.wordOr("type", "");
            if ((type != "forces" && type != "forceCoeffs") || !f.find("patches")) continue;
            for (auto& t : f.at("patches").tokens) if (t.kind == Token::WORD || t.kind == Token::STRING) c.forcePatches.push_back(t.s);
            if (f.find("rhoInf")) c.rhoInf = f.scalar("rhoInf");
            if (f.find("CofR")) c.CofR = f.vec("CofR");
            if (f.find("dragDir")) { c.dragDir = f.vec("dragDir"); c.hasDragDir = true; }
        }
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

} // namespace gf
