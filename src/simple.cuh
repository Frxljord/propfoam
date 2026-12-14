// simple.cuh: GPU twin of OpenFOAM v2512 simpleFoam + MRF + kOmegaSSTGamma (propeller case).
#pragma once
#include "foam_io.hpp"
#include "fvcore.cuh"
#include "linsolve.cuh"
#include "ofsolvers.cuh"
#include "ncc.hpp"

#include <array>
#include <functional>
#include <memory>
#include <map>
#include <string>

namespace gf {

struct CaseConfig {
    // transport / MRF
    double nu = 1.5e-5;
    std::array<double, 3> Omega{0, 0, 0}, origin{0, 0, 0};
    std::string zone = "rotatingZone";
    // SIMPLE
    int nNonOrth = 0;
    double relaxP = 1, relaxU = 1, relaxK = 1, relaxOmega = 1, relaxGamma = 1;
    std::map<std::string, double> residualControl;
    SolverCtl solP, solU, solK, solOmega, solGamma;
    // schemes (validated against fvSchemes, see Simple::validateCase)
    // gradSchemes: per-field entries grad(p), grad(U), grad(k), grad(omega), grad(gammaInt), else default
    GradSpec gradDefault, gradP, gradU{0, true}, gradK, gradOmega, gradGamma;
    bool consistent = false;   // SIMPLE consistent yes: SIMPLEC (rAtU = 1/(1/rAU - H1))
    double snGradLimit = 0.33;   // limitedSnGrad coefficient; < 0: unlimited 'corrected'
    bool kLinearUpwind = false, omegaLinearUpwind = false;   // div(phi,k|omega): 'bounded Gauss linearUpwind grad(.)' instead of upwind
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
    // run control
    int endIter = 2000; int writeInterval = 1000;
    // ---- transient (PIMPLE). transient = ddtSchemes default Euler | backward; otherwise steady SIMPLE.
    bool transient = false, backward = false;
    double deltaT = 0, startTime = 0, endTime = 0, writeDeltaT = 0;
    int nOuter = 1, nCorr = 1;
    bool momentumPredictor = true, turbOnFinalOnly = true, correctPhi = true;
    double relaxPFinal = 1, relaxUFinal = 0, relaxKFinal = 0, relaxOmegaFinal = 0, relaxGammaFinal = 0;
    SolverCtl solPFinal, solUFinal, solKFinal, solOmegaFinal, solGammaFinal, solPcorr;
    bool mrf = true;            // MRF source terms (off when the zone physically moves)
    bool moving = false;        // constant/dynamicMeshDict: solid-body rotation of `zone`, coupled by NCC
    std::vector<int> cellPerm, bfacePerm;    // 180-degree symmetric rotor: cell / boundary face images
    bool startRelabelled = false;            // the start position uses the renumbered rotor
    bool boundedU = true, boundedK = true, boundedOmega = true, boundedGamma = true;
    bool lustU = false;         // div(phi,U): 'Gauss LUST grad(U)' instead of linearUpwind
};
CaseConfig readCaseConfig(const std::string& caseDir);

struct IterPerf { std::map<std::string, Perf> first; std::map<std::string, std::vector<Perf>> all; };

struct GpuMotion;

class Simple {
public:
    Simple(const Mesh& mesh, const std::string& caseDir, const std::string& startTime, const CaseConfig& cfg);
    ~Simple();
    void iterate();                         // one SIMPLE iteration, or one PIMPLE time step if cfg.transient
    // ---- transient / moving mesh. For a moving case construct Simple on a mesh already stitched at the start
    // angle and call enableMotion() with the same objects.
    void enableMotion(SlidingMesh& sliding, Mesh& stitched);
    double time = 0, courantMax = 0, motionSeconds = 0;
    long position = 0;                      // mesh position index: rotor angle / (deg per step)
    std::function<void()> onMeshChange;     // e.g. rebuild an external pressure solver
    bool converged() const;                 // residualControl satisfied by the last iteration
    int iter = 0;
    IterPerf perf;                          // last iteration solver performance
    std::function<void(const std::string&)> hook;  // called at every named stage (twin tests)
    std::map<std::string, double> stageTime;      // accumulated seconds per stage
    bool timing = false;
    // Optional synchronous pressure backend; receives boundary-completed LDU arrays.
    std::function<Perf(const double*, const double*, const double*, double*, const SolverCtl&, bool)> pressureSolve;

    // forces on a patch (forces function object, rhoInf): pressure, viscous force and moments about origin
    void forces(double Fp[3], double Fv[3], double Mp[3], double Mv[3]);
    std::vector<std::string> forcePatchNames;   // the patches forces() sums over, resolved from cfg.forcePatches
    void write(const std::string& dir);

    // state (public for tests)
    const Mesh& hm; DeviceMesh dmesh; DM m; CaseConfig cfg;
    Field U, p, k, omega, nut, gam, yF;
    DArray<double> phi, Pklim, pPrevIn, pPrevB;
    // stage outputs exposed to tests
    DArray<double> gradU, gradUb;           // 9*nC, 9*nB (cellLimited grad(U) used in UEqn)
    DArray<double> lsInv, lsP, lsN;          // leastSquaresVectors: inverse dd tensor (6/cell), owner/neighbour vectors (3/face)
    void buildLeastSquares();
    DArray<double> rAtU, H1c;               // SIMPLEC: 1/(1/rAU - H1) and H1 (cell values)
    DArray<double> rAU, HbyA, HbyAb, phiHbyA, Hcell;
    Matrix MU, MU2, Mp, Mk, Momega, Mgam;
    // turbulence intermediates (exposed for tests)
    DArray<double> divU, tGradU, tGradUb, S2, S2b, GbyNu0, G, CDk, CDkb, F1, F1b, F23, F23b;
    DArray<double> gVort, gS, gdVdy;
    DArray<double> hmax, delta, fdTilda;     // IDDES only: max cell width, filter width, RANS weight (1 RANS, 0 LES)

    // operators
    void gradScalar(const FV& F, int c, GradSpec gs, double* gi, double* gb, int col, int ldc);
    void gradField(Field& F, double* gi, double* gb);   // uses F.gs   // F.nComp==1: 3 comps; 3: tensor
    void interp(const double* cin, const double* bin, double* out);
    void surfaceIntegrate(const double* ssf, double* out);
    void laplacian(Matrix& M, int comp0, Field& F, const double* gammaMagSf, double sign, bool storeFFC, const double* gradIn);
    void convectionUpwind(Matrix& M, Field& F, const double* weights);
    void linearUpwindCorrection(Matrix& M, const double* gradScalar3);   // explicit linearUpwind correction for a scalar, g = 3*nC
    void boundedSp(Matrix& M);
    void relax(Matrix& M, Field& F, double alpha);
    void solveMatrix(Matrix& M, Field& F, int c, const SolverCtl& ctl, bool symmetric, const char* name, bool reuseMatrix = false);
    void iterateBody();
    void readPerformance();
    struct IterGraph { cudaGraphExec_t exec = nullptr; bool endForward = true; std::vector<std::string> slotNames; };
    std::map<bool, IterGraph> iterGraphs;
    DArray<SolveState> slots; DArray<double> boundCount, boundTmp;
    std::vector<std::string> slotNames;
    int nIterDone = 0;
    void evaluateBCs(Field& F);
    void updateMixedVF(Field& F);
    void mrfCorrectBoundaryVelocity();
    void bound(Field& F, double lower);
    // transient state
    SlidingMesh* sliding = nullptr; Mesh* movingMesh = nullptr;
    int nSteps = 0; double ddtC = 1, ddtC0 = 1, ddtC00 = 0;    // ddt coefficients of this step
    bool finalOuter = true;
    DArray<double> U0, U00, Ub0, Ub00, k0, k00, om0, om00, ga0, ga00, phi0, phi00, Uf, Uf0, Uf00, meshPhi, ddtFlux;
    Field pcorr;
    void allocMeshArrays();
    void initTransient();
    void timeStep();
    void storeOldTimes();
    void moveMesh();
    // mesh motion on the GPU (motion.cu); needs an external pressure solver (GAMG agglomerates on the host)
    std::shared_ptr<GpuMotion> gpu;
    DArray<int> faceBase, faceBaseOld, faceWhere;   // base-mesh face of every current face (-1: interface)
    DArray<double> UfOld, UfOld0;
    DArray<int8_t> movingWall;
    // Precompute: every position at startup. Online: on the device when its step needs it.
    // Background: on the device, one step ahead, while the solver runs.
    enum class MoverMode { Precompute, Online, Background };
    MoverMode moverMode = MoverMode::Precompute;
    void moverReport() const;
    bool gpuMotionPossible() const;
    void prepareGpuMotion();
    void assembleOnGpu();
    void checkGpuMesh();
    void relabel();
    void movingWallVelocity(double angleStep);
    void updateSlipWalls();
    void makeFaceVelocity();
    void fluxFromFaceVelocity();
    void correctFlux();
    void computeDdtFlux();
    void courant();
    void ddt(Matrix& M, int nComp, const double* old, const double* oldOld);

public:  // (extended __device__ lambdas require public enclosing functions)
    void readFields(const std::string& dir);
    // boundary-condition dictionaries read with each field; write() keeps them so output is restartable
    std::map<std::string, std::map<std::string, PatchFieldData>> bcDicts;
    void correctNutInitial();
    void correctNutWall();   // wall-function values of nut after correctNut()
    void selectForcePatches();
    void momentumAndPressure();
    void turbulence();
    void gammaEquation();
    void stage(const char* name) { if (hook) hook(name); }
    LinearSolver ls;
    OFSolvers ofs;
    DArray<double> perUp, perLo;              // periodic solve coefficients
    DArray<double> csrVal, dTmp, bTmp, xTmp, wk1, wk2, wk3, wk4, sTmp, fTmp, fTmp2, fTmp3;
};

} // namespace gf
