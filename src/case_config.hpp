// case_config.hpp: everything the flow solver reads from the case dictionaries.
#pragma once
#include "solver_ctl.hpp"
#include "vec.hpp"

#include <array>
#include <map>
#include <string>
#include <vector>

namespace gf {

struct CaseConfig {
    // transport / MRF
    double nu = 1.5e-5;
    std::array<double, 3> Omega{0, 0, 0}, origin{0, 0, 0};
    std::string zone = "rotatingZone";
    // SIMPLE
    int nNonOrth = 0;
    double relaxP = 1, relaxU = 1, relaxK = 1, relaxOmega = 1, relaxGamma = 1, relaxNuTilda = 1;
    std::map<std::string, double> residualControl;
    SolverCtl solP, solU, solK, solOmega, solGamma, solNuTilda;
    // schemes (validated against fvSchemes, see Simple::validateCase)
    // gradSchemes: per-field entries grad(p), grad(U), grad(k), grad(omega), grad(gammaInt), else default
    GradSpec gradDefault, gradP, gradU{0, true}, gradK, gradOmega, gradGamma, gradNuTilda;
    bool consistent = false;   // SIMPLE consistent yes: SIMPLEC (rAtU = 1/(1/rAU - H1))
    double snGradLimit = 0.33;   // limitedSnGrad coefficient; < 0: unlimited 'corrected'
    bool kLinearUpwind = false, omegaLinearUpwind = false;   // div(phi,k|omega): 'bounded Gauss linearUpwind grad(.)' instead of upwind
    // SpalartAllmarasSALSA (strain-adaptive linear SA, Rung et al. 2003; the formulation of github.com/JanisGeise/OF_SA_SALSA).
    // One transported variable, nuTilda; k, omega and gammaInt are not used. Steady and transient, not the IDDES/fast paths.
    bool salsa = false;
    bool nuTildaLinearUpwind = false, boundedNuTilda = true;   // div(phi,nuTilda)
    double saSigma = 0.66666, saKappa = 0.41, saCb1 = 0.1355, saCb2 = 0.0, saCw2 = 0.3, saCw3 = 2.0, saCv1 = 7.1, saCs = 0.3;
    bool saFt2 = false; double saCt3 = 1.2, saCt4 = 0.5;
    bool useSmod = true;        // production from the strain rate S* (1/chi + fv1) instead of the vorticity Stilda
    bool useGamma = true;       // Cb1 scaled by Gamma_eff (the strain adaptation); off: plain Spalart-Allmaras
    bool useRmod = true;        // Edwards' r: min(1.6 tanh(0.7 Psi/Shat), 10), Psi = sqrt(rhoInf/rho) nuTilda/(kappa y)^2
    double saRhoInf = 1.0;      // only enters useRmod; the solver is incompressible, so rho = 1
    double nuTildaMin = 0;
    // kOmegaSST(Base) coefficients
    double alphaK1 = 0.85, alphaK2 = 1.0, alphaOmega1 = 0.5, alphaOmega2 = 0.856, gamma1 = 5.0 / 9.0, gamma2 = 0.44;
    double beta1 = 0.075, beta2 = 0.0828, betaStar = 0.09, a1 = 0.31, b1 = 1.0, c1 = 10.0;
    bool decayControl = false; double kInf = 0, omegaInf = 0;
    double kMin = SMALL, omegaMin = SMALL;
    // kOmegaSSTGamma: the gamma-transition variant. Off for plain kOmegaSST.
    bool transition = true;
    // kOmegaSSTGamma coefficients
    double Flength = 100, ca2 = 0.06, ce2 = 50, sigmaGamma = 1, CTU1 = 100, CTU2 = 1000, CTU3 = 1;
    double CPG1 = 14.68, CPG1lim = 1.5, CPG2 = -7.34, CPG2lim = 3, CPG3 = 0, Ck = 1, CSEP = 1, ReThetacLim = 1100;
    // kOmegaSSTGammaIDDES (simulationType LES): OpenFOAM v2512 kOmegaSSTIDDES + IDDESDelta on top of SST-gamma
    bool iddes = false, fe = true;
    double CDESkom = 0.82, CDESkeps = 0.60, Cdt1 = 20, Cdt2 = 3, Cl = 5, Ct = 1.87, kappaDES = 0.41;
    double Cw = 0.15, deltaCoeff = 2;        // IDDESDelta, maxDeltaxyz
    // wall functions (wallFunctionCoefficients defaults)
    double Cmu = 0.09, kappa = 0.41, E = 9.8, wfBeta1 = 0.075, blendN = 2;
    // kLowReWallFunction
    double kCeps2 = 1.9, kCk = -0.416, kBk = 8.366, kC = 11.0;
    // nutUSpaldingWallFunction coefficients
    double nutKappa = 0.41, nutE = 9.8;
    // omegaWallFunction 'blended yes' (OpenFOAM 13): exponential blending of omega and of the production
    bool omegaBlended = false;
    // forces: patch names or regular expressions of the case's forces function objects (empty: the rotating walls)
    double rhoInf = 1.225; std::vector<std::string> forcePatches; std::array<double, 3> CofR{0, 0, 0};
    std::array<double, 3> dragDir{1, 0, 0}; bool hasDragDir = false;   // forceCoeffs dragDir: the flow direction, used to find the trailing edge (skinFrictionSign)
    // run control
    int endIter = 2000; int writeInterval = 1000;
    // ---- transient (PIMPLE). transient = ddtSchemes default Euler | backward; otherwise steady SIMPLE.
    bool transient = false, backward = false;
    // ddtSchemes default BDF2OPT [theta]: (1-theta) BDF2 + theta BDF3 (theta 0.48 unless given); implies backward
    bool bdf2opt = false; double bdf2optTheta = 0.48;
    double deltaT = 0, startTime = 0, endTime = 0, writeDeltaT = 0;
    int nOuter = 1, nCorr = 1;
    bool momentumPredictor = true, turbOnFinalOnly = true, correctPhi = true;
    double relaxPFinal = 1, relaxUFinal = 1, relaxKFinal = 1, relaxOmegaFinal = 1, relaxGammaFinal = 1, relaxNuTildaFinal = 1;   // 1: no under-relaxation, but a diagonally dominant matrix
    SolverCtl solPFinal, solUFinal, solKFinal, solOmegaFinal, solGammaFinal, solNuTildaFinal, solPcorr;
    bool mrf = true;            // MRF source terms (off when the zone physically moves)
    bool moving = false;        // constant/dynamicMeshDict: solid-body rotation of `zone`, coupled by NCC
    std::vector<int> cellPerm, bfacePerm;    // 180-degree symmetric rotor: cell / boundary face images
    bool startRelabelled = false;            // the start position uses the renumbered rotor
    bool boundedU = true, boundedK = true, boundedOmega = true, boundedGamma = true;
    bool lustU = false;         // div(phi,U): 'Gauss LUST grad(U)' instead of linearUpwind
};
CaseConfig readCaseConfig(const std::string& caseDir);

} // namespace gf
