// ofsolvers.cuh: OpenFOAM's linear solvers on the GPU (v2512 semantics, serial):
//   smoothSolver  (symGaussSeidel | GaussSeidel | DIC | DICGaussSeidel)
//   PCG           (DIC)
//   GAMG          (faceAreaPair pair agglomeration, Galerkin coarse matrices, V-cycle with correction
//                  scaling, smoothers as above, coarsest level PCG-DIC)
// Experimental GAMG smoother: Chebyshev (Jacobi-preconditioned polynomial).
// Every recurrence follows OpenFOAM's operation order (see ldu.cuh). Global sums use deterministic tree
// reductions instead of a sequential loop; this only affects the last bits of normalisation factors,
// residual norms and GAMG scaling factors.
#pragma once
#include "ldu.cuh"

#include <tuple>

#include <memory>

namespace gf {

struct Mesh;
struct GamgHierarchy;

// Jacobi-preconditioned Chebyshev polynomial (symmetric definite operators).
// bound is a device scalar: 1.05 times the Gershgorin upper bound of D^-1 A.
// loNb / loCoef: cache of the lower faces filled for the cached row formula (optional)
void prepareChebyshev(const LduView& A, double* invD, double* bound, int* loNb = nullptr, double* loCoef = nullptr);
void chebyshevSmooth(const LduView& A, const double* invD, const double* bound,
                     double* x, const double* b, double* work, int degree, double ratio, int nSweeps);

class OFSolvers {
public:
    explicit OFSolvers(const Mesh& mesh);
    OFSolvers(const Mesh& mesh, LduAddr&& addressing);   // addressing assembled on the device
    ~OFSolvers();
    // new face addressing for the same cells (moving mesh): work arrays are kept, everything that depends on
    // the addressing is dropped. `addressing` receives the old arrays, to be filled again for the next step.
    void rebind(LduAddr& addressing);
    // Low-precision GAMG on a sliding mesh. The cells never change, so the levels are built once, from the faces that do not slide
    // (both sides apart); updateSliding() sets the couplings across the interface of each position.
    // face: their indices; regular face i is face regularFace[i] of the current addressing (to be filled by the caller).
    void enableSliding(const Mesh& base, const std::vector<int>& regular, const SolverCtl& ctl);
    void updateSliding(int n, const int* face, const int* owner, const int* neighbour);
    bool sliding = false; DArray<int> regularFace; DArray<double> regularUp;
    // solve (d + offdiag) psi = b; up/lo per internal face (lo == nullptr: symmetric).
    // solveAsync: no host synchronisation; performance goes to st (device). Each distinct call site is
    // recorded once as a CUDA graph with device-side convergence loops; inside an enclosing capture it is
    // recorded into that capture instead.
    // reuseMatrix: GAMG only; caller guarantees unchanged coefficients/settings
    // and no intervening solve that overwrites work arrays. Reuse factors, while
    // still advancing the agglomeration direction exactly as for a fresh solve.
    void solveAsync(const double* d, const double* up, const double* lo, const double* b, double* psi, const SolverCtl& ctl, SolveState* st, bool reuseMatrix = false);
    Perf solve(const double* d, const double* up, const double* lo, const double* b, double* psi, const SolverCtl& ctl);
    const LduAddr& addr() const { return a0; }
    std::vector<int> gamgLevelSizes(bool forwardStart);
    bool coloured = false;   // multicolour GS/DIC sweeps instead of OpenFOAM's exact cell order
    // account for a GAMG solve done elsewhere (agglomeration direction state, cacheAgglomeration no)
    void skipGamgSolve(const SolverCtl& ctl);

public:  // (extended __device__ lambdas need public enclosing functions)
    void allocateWork();
    bool agglomerate(const SolverCtl& ctl);   // agglomeration direction of this GAMG solve; advances forward_
    void smoothSolver(const LduView& A, const double* b, double* psi, const SolverCtl& ctl, SolveState* st);
    void pcg(const LduView& A, const double* b, double* psi, const SolverCtl& ctl, SolveState* st);
    void gamg(const LduView& A, const double* b, double* psi, const SolverCtl& ctl, SolveState* st, bool dir, bool reuseMatrix, bool reuseCoarse, bool warm);
    void smooth(const LduAddr& a, const LduView& A, const std::string& smoother, double* rD, double* psi, const double* b,
                double* bPrime, double* rA, int nSweeps, bool rDready,
                const double* chebyBound = nullptr, int chebyDegree = 3, double chebyRatio = 20);
    void normFactor(const LduView& A, const double* b, const double* psi, double* Apsi, double* r);
    void prepareCG(const SolverCtl& ctl);
    void prepareSlidingLevels(const SolverCtl& ctl);
    GamgHierarchy& hierarchy(bool forwardStart, const SolverCtl& ctl);

    const Mesh& mesh;
    LduAddr a0;
    DArray<double> Apsi, r, bPrime, rA, rD, wA, pA, scal;
    DArray<double> chebyBound, cgQ, cgS; DArray<float> cgE, cgR, cgQ32, cgP;   // cg*: flexible CG around the low-precision V-cycle
    DArray<int> chebyFineNb; DArray<double> chebyFineCoef;   // finest-level lower-face cache (Chebyshev)
    std::unique_ptr<GamgHierarchy> H[2];
    DArray<SolveState> state;
    using SolveKey = std::tuple<const SolverCtl*, const double*, const double*, const double*, const double*, double*, SolveState*, bool, bool, bool, bool, bool, bool, float*>;
    GraphCache<SolveKey> solveGraphs;
    bool gamgForward = true;          // pairGAMGAgglomeration::forward_ (static in OpenFOAM, toggles every pass)
    bool gamgCachedBuilt = false; bool gamgCachedDir = true;
    bool psiKept = false;            // set by the caller: psi is unchanged since the previous solve, which had the same matrix (reuseMatrix)
    float* guess = nullptr;          // set by the caller for SolverCtl::cycleGuess: the change of psi in an earlier similar solve (0: none); replaced by that of this solve
    bool coefsFitFloat = false;      // set by the caller: the off-diagonals of the matrix are exactly representable in FP32
    unsigned preparedDirections = 0; // reset at the first solve of each unchanged-matrix sequence
};

} // namespace gf
