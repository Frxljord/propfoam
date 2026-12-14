// potential.cuh: GPU twin of OpenFOAM v2512 potentialFoam, with MRF.
// Solves laplacian(Phi) = div(phi) for the velocity potential, corrects the flux, reconstructs U and optionally
// computes the flow-direction filtered Euler pressure (-writep).
#pragma once
#include "fvcore.cuh"
#include "linsolve.cuh"
#include "ofsolvers.cuh"

#include <array>
#include <functional>
#include <map>
#include <memory>
#include <string>

namespace gf {

struct PotentialOptions {
    bool initialiseUBCs = false, writep = false, writephi = false, writePhi = false;
    std::string pName = "p";
};

// one MRF zone of constant/MRFProperties
struct MrfZone {
    std::string name;
    std::array<double, 3> Omega{0, 0, 0}, origin{0, 0, 0};
    std::vector<int8_t> face;   // per face: 0 not in zone, 1 moving with the frame (internal / included), 2 excluded patch
};

class PotentialFlow {
public:
    // reads dictionaries and fields of CASE/startTime; mesh must have been read from the same case
    PotentialFlow(const Mesh& mesh, const std::string& caseDir, const std::string& startTime, const PotentialOptions& opt);
    void solve();
    void write(const std::string& dir);

    // Optional external backend for both Poisson equations (AMGX); else the case's own solver, natively.
    std::function<Perf(const double*, const double*, const double*, double*, const SolverCtl&, bool)> pressureSolve;
    SolverCtl solPhi, solP;
    int nNonOrth = 0;
    std::vector<MrfZone> zones;
    double continuityError = 0, velocityError = 0;

    const Mesh& hm;
    DeviceMesh dmesh;
    DM m;
    OFSolvers ofs;
    Field U, p, Phi;
    DArray<double> phi;

public:  // (extended __device__ lambdas require public enclosing functions)
    enum class Conv { LinearUpwind, Upwind, Linear, LUST };
    void readDictionaries(const std::string& caseDir);
    void readFields(const std::string& dir);
    void flux(const double* u, const double* ub, double* out);     // fvc::flux(U) = Sf & interpolate(U)
    void mrfFlux(bool relative);
    void adjustPhi();
    void surfaceIntegrate(const double* ssf, double* out);
    void gradient(Field& F, int c, GradSpec gs, double* gi, double* gb, int col, int ldc);
    void poisson(Field& F, GradSpec gs, double limit, const double* su, bool needRef, long refCell, double refValue,
                 const SolverCtl& ctl, const char* name, int corr);
    void reconstruct();
    void correctVelocityBCs();
    void totalPressureUpdate();
    void eulerPressure();

    PotentialOptions opt;
    std::string dir0;
    double phiLimit = 1, pLimit = 1;            // snGrad limiter of laplacian(1,Phi) / laplacian(p); < 0: corrected
    GradSpec gradPhi, gradP, gradU;
    Conv conv = Conv::LinearUpwind; bool boundedU = false;
    bool phiNeedRef = false, pNeedRef = false, adjust = false;
    long phiRefCell = 0, pRefCell = 0; double phiRefValue = 0, pRefValue = 0;
    std::map<std::string, std::map<std::string, PatchFieldData>> bcDicts;
    DArray<double> lsInv, lsP, lsN, gMSf, divPhi, grad, gradB, ffcTmp, dTmp, bTmp;
    Matrix M;
    int nSolves = 0;
};

} // namespace gf
