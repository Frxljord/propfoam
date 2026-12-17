// simple.cuh: GPU twin of OpenFOAM v2512 simpleFoam + MRF + kOmegaSSTGamma (propeller case).
#pragma once
#include "case_config.hpp"
#include "foam_io.hpp"
#include "fvcore.cuh"
#include "linsolve.cuh"
#include "ofsolvers.cuh"
#include "ncc.hpp"

#include <array>
#include <chrono>
#include <functional>
#include <memory>
#include <map>
#include <string>

namespace gf {

struct IterPerf { std::map<std::string, Perf> first; std::map<std::string, std::vector<Perf>> all; };

struct GpuMotion;
struct FastData;   // fast.cuh

// kOmegaSST blending and limiter functions (device)
struct SST {
    double alphaK1, alphaK2, alphaOmega1, alphaOmega2, gamma1, gamma2, beta1, beta2, betaStar, a1, b1, c1, nu;
    bool transition;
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
        if (!transition) return f1;
        // kOmegaSSTGamma: max(F1, F3), F3 = exp(-pow(Ry/120, 8)), Ry = y*sqrt(k)/nu
        const double Ry = y * sqrt(k) / nu;
        const double F3 = exp(-pow(Ry / 120.0, 8.0));
        return fmax(f1, F3);
    }
    // kOmegaSST::correctNut: a1*k/max(a1*omega, b1*F23*sqrt(S2))
    __device__ double nut(double k, double om, double y, double S2) const { return a1 * k / fmax(a1 * om, b1 * F2(k, om, y) * sqrt(S2)); }
};

// accumulates the wall time of successive stages (only when enabled; then the device is synchronised at each)
class StageClock {
public:
    StageClock(bool on, std::map<std::string, double>& sink) : on_(on), sink_(sink) {}
    void lap(const char* name)
    {
        if (!on_) return;
        CK(cudaDeviceSynchronize());
        const auto t1 = std::chrono::steady_clock::now();
        sink_[name] += std::chrono::duration<double>(t1 - t0_).count();
        t0_ = t1;
    }
private:
    const bool on_;
    std::map<std::string, double>& sink_;
    std::chrono::steady_clock::time_point t0_ = std::chrono::steady_clock::now();
};

class Simple {
public:
    Simple(const Mesh& mesh, const std::string& caseDir, const std::string& startTime, const CaseConfig& cfg, const std::string& initDir = "");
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
    // post-processing fields written next to the solution: any of yPlus, wallShearStress, skinFrictionSign, Q, lambda2 (or "all")
    std::vector<std::string> derivedFields;
    std::array<double, 3> skinDir{0, 0, 0}; bool hasSkinDir = false;   // skinFrictionSign: global direction towards the TE (else against the rotation, else the TE point from dragDir)
    std::map<std::string, Field> derivedTmp;   // computed by computeDerived(), written and cleared by write()
    void computeDerived();

    // state (public for tests)
    const Mesh& hm; DeviceMesh dmesh; DM m; CaseConfig cfg;
    Field U, p, k, omega, nut, gam, yF, nuTilda;   // nuTilda: SpalartAllmarasSALSA only (then k, omega, gam are unused)
    DArray<double> phi, Pklim, pPrevIn, pPrevB;
    // stage outputs exposed to tests
    DArray<double> gradU, gradUb;           // 9*nC, 9*nB (cellLimited grad(U) used in UEqn)
    DArray<double> lsInv, lsP, lsN;          // leastSquaresVectors: inverse dd tensor (6/cell), owner/neighbour vectors (3/face)
    void buildLeastSquares();
    DArray<double> rAtU, H1c;               // SIMPLEC: 1/(1/rAU - H1) and H1 (cell values)
    DArray<double> rAU, HbyA, HbyAb, phiHbyA, Hcell;
    Matrix MU, MU2, Mp, Mk, Momega, Mgam, Mnu;
    // turbulence intermediates (exposed for tests)
    DArray<double> divU, tGradU, tGradUb, S2, S2b, GbyNu0, G, CDk, CDkb, F1, F1b, F23, F23b;
    DArray<double> gVort, gS, gdVdy;
    DArray<double> hmax, delta, fdTilda;     // IDDES only: max cell width, filter width, RANS weight (1 RANS, 0 LES)

    // operators
    void gradScalar(const FV& F, int c, GradSpec gs, double* gi, double* gb, int col, int ldc);
    void gradField(Field& F, double* gi, double* gb);   // uses F.gs   // F.nComp==1: 3 comps; 3: tensor
    void surfaceIntegrate(const double* ssf, double* out);
    void laplacian(Matrix& M, int comp0, Field& F, const double* gammaMagSf, double sign, bool storeFFC, const double* gradIn);
    void convectionUpwind(Matrix& M, Field& F, const double* weights);
    void linearUpwindCorrection(Matrix& M, const double* gradScalar3);   // explicit linearUpwind correction for a scalar, g = 3*nC
    void boundedSp(Matrix& M);
    void relax(Matrix& M, Field& F, double alpha);
    void solveMatrix(Matrix& M, Field& F, int c, const SolverCtl& ctl, bool symmetric, const char* name, bool reuseMatrix = false);
    void solveSystem(Matrix& M, const double* d, const double* b, Field& F, int c, const SolverCtl& ctl, bool symmetric, const char* name, bool reuseMatrix = false);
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
    int nSteps = 0; double ddtC = 1, ddtC0 = 1, ddtC00 = 0, ddtC000 = 0;    // ddt coefficients of this step
    bool finalOuter = true;
    // the value in effect: `finalValue` in the last outer corrector of a time step (the ...Final entries)
    template <class T> const T& forThisCorrector(const T& value, const T& finalValue) const { return cfg.transient && finalOuter ? finalValue : value; }
    Field urel, un;   // gammaInt: velocity relative to the rotating frame, and its wall-normal component
    void recordHostSolve(SolveState* st, const Perf& P);
    DArray<double> U0, U00, U000, Ub0, Ub00, Ub000, k0, k00, k000, om0, om00, om000, ga0, ga00, ga000, nt0, nt00, nt000, phi0, phi00, phi000, Uf, Uf0, Uf00, Uf000, meshPhi, ddtFlux;
    Field pcorr;
    void allocMeshArrays();
    void initTransient();
    void timeStep();
    void storeOldTimes();
    void moveMesh();
    // mesh motion on the GPU (motion.cu); needs AMGX or the low-precision V-cycle (see gpuMotionPossible)
    std::shared_ptr<GpuMotion> gpu;
    DArray<int> faceBase, faceBaseOld, faceWhere;   // base-mesh face of every current face (-1: interface)
    DArray<double> UfOld, UfOld0, UfOld00;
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
    void makeRelative(bool lastOfStep);
    void fluxFromFaceVelocity();
    void correctFlux();
    void computeDdtFlux();
    void courant();
    void ddt(Matrix& M, int nComp, const double* old, const double* oldOld, const double* old3);

public:  // (extended __device__ lambdas require public enclosing functions)
    void readFields(const std::string& dir, const std::string& initDir);   // initDir (if not empty): U, and p and phi where present, come from it
    // boundary-condition dictionaries read with each field; write() keeps them so output is restartable
    std::map<std::string, std::map<std::string, PatchFieldData>> bcDicts;
    void correctNutInitial();
    void correctNutWall();   // wall-function values of nut after correctNut()
    void correctNut(const double* S2, const double* S2b);
    void selectForcePatches();
    void warnDecayControl() const;   // kInf/omegaInf that contradict the inflow k/omega
    void addPatchForces(const Patch& patch, double Fp[3], double Fv[3], double Mp[3], double Mv[3]);
    void momentumAndPressure();
    // ---- momentum.cu: UEqn.H
    void momentumEquation(Matrix& M);
    void momentumConvection(Matrix& M);
    void momentumStress(Matrix& M);
    void momentumPredictorSolve(Matrix& M);
    // ---- momentum.cu: pEqn.H
    void pressureCorrector(Matrix& UEqn, int corr, int nCorr, StageClock& clock);
    void computeRAUAndH(Matrix& UEqn);
    void computeHbyA();
    void computePhiHbyA();
    void simplecCorrection(Matrix& UEqn);
    void updateTotalPressure();
    void solvePressureEquation(const double* rq, int corr, int nCorr);
    void relaxPressure();
    void correctVelocity(const double* rq, bool lastCorr);
    // ---- turbulence.cu
    void turbulence();
    SST sst() const;
    void computeDivU();
    void computeStrainAndProduction();
    void omegaWallFunction();
    void computeBlendingFunctions();
    void upwindTransport(Matrix& M, Field& F, bool linearUpwind, bool bounded);
    void sstDiffusivity(double alpha1, double alpha2);
    void omegaEquation();
    void constrainOmegaWallCells(Matrix& M);
    void kLowReWallFunction();
    void computeDissipation(double* dis);
    void kEquation();
    void gammaEquation();
    void computeTransitionFlowFeatures();
    void computeTransitionOnset();
    void solveGammaEquation();
    void computePkLimiter();
    // ---- salsa.cu: SpalartAllmarasSALSA
    void salsaTurbulence();
    void correctNutSalsa();     // nut = nuTilda fv1 (and the nut wall treatment)
    // ---- fast.cu: the same equations with mixed-precision assembly
    void updateFast();
    bool enableFast(const AssemblyPrecision& p);   // false: not available for this case, nothing changed
    std::vector<DArray<float>> pGuess; int nPSolves = 0;   // SolverCtl::cycleGuess: one per pressure solve of a time step
    float* pressureGuess(const SolverCtl& ctl);
    AssemblyPrecision prec;                   // set by enableFast()
    bool momentumNeedsFP64Matrix() const;     // the matrix of fastMomentumEquation() is also read by FP64 code
    std::shared_ptr<FastData> fast;           // set by enableFast()
    template <int NC, bool LIM> void fastGradient(const Field& F, const float* G, float* g, float* gb, bool wallOnly);
    template <bool LIM> void fastGradientPair(const Field& E, const Field& F, const float* G, float* ge, float* geb, float* gf, float* gfb);
    void fastBoundaryGrad(const Field& F, const float* g, float* gb);
    void fastGrad(const Field& F, float* g, float* gb, bool wallOnly = false);
    void fastGradPair(const Field& E, float* ge, float* geb, const Field& F, float* gf, float* gfb);
    void fastMomentumAndPressure();
    void fastMomentumEquation(Matrix& M);
    void fastMomentumSolve(Matrix& M);
    void fastHbyA(Matrix& M);
    void fastFluxes();
    void fastPressureEquation(const double* rq, bool lastCorr);
    struct DdtTerm {
        double c = 0, c0 = 0, c00 = 0, c000 = 0; const double *a = nullptr, *b = nullptr, *e = nullptr;
        __device__ double source(size_t i) const { return a ? c0 * a[i] - c00 * b[i] + c000 * e[i] : 0.0; }
    };
    DdtTerm ddtTerm(const double* old, const double* oldOld, const double* old3) const;
    void fastSolve(Matrix& M, const double* src, const float* gp, Field& F, int c, const SolverCtl& ctl, bool symmetric, const char* name, bool reuse = false);
    template <class D> void fastScalarFaces(Matrix& M, Field& F, const float* g, bool limited, bool linearUpwind, const SolverCtl& ctl, D diffusivity);
    template <class D> void fastScalarBoundary(Matrix& M, Field& F, D diffusivity);
    bool pairedKOmega() const;
    void fastKOmegaFaces();
    template <bool WALL, class S> void fastScalarCells(Matrix& M, Field& F, bool bounded, double alpha, const SolverCtl& ctl, const float* fc, const DdtTerm& dt, S sources);
    bool fastSmootherFits(const SolverCtl& ctl) const;
    template <int NC> void fastSmooth(Field& F, const SolverCtl& ctl, const char* const* names);
    void fastScalarSolve(Matrix& M, Field& F, const SolverCtl& ctl, const char* name);
    void fastTurbulence();
    void fastNut();
    void fastOmega();
    void fastK();
    void fastGamma();
    void stage(const char* name) { if (hook) hook(name); }
    LinearSolver ls;
    OFSolvers ofs;
    DArray<double> perUp, perLo;              // periodic solve coefficients
    DArray<double> csrVal, dTmp, bTmp, wk1, wk2, wk3, wk4, sTmp, fTmp, fTmp3;
};

} // namespace gf
