// ldu.cuh: OpenFOAM lduMatrix operations on the GPU, reproducing OpenFOAM's per-cell operation order.
//
// Faces are in OpenFOAM upper-triangular order (grouped by owner = lowerAddr, ascending). For a cell c the
// faces with c as neighbour (upperAddr) all precede the faces it owns, so "lo faces then own faces, each
// ascending" is exactly the face-loop order of lduMatrix::Amul/residual/sumA.
//
// Sequential recurrences execute in dependency-level order: large meshes use
// one grid per level, while coarse meshes walk the levels inside one block.
// Cells within a level are independent; each cell retains OpenFOAM's operation order.
#pragma once
#include "gpu.cuh"

#include <string>
#include <vector>

namespace gf {

struct LduAddr {
    int n = 0, nF = 0;
    DArray<int> l, u;                 // lowerAddr (owner), upperAddr (neighbour)
    DArray<int> loStart, loFace;      // per cell: faces with u == c, ascending
    DArray<int> ownStart;             // per cell: owned faces [ownStart[c], ownStart[c+1])
    DArray<int> fwdOrder, bwdOrder;   // cells sorted by forward / backward dependency level
    int nFwdLevels = 0, nBwdLevels = 0;
    int maxFwdWidth = 0, maxBwdWidth = 0;
    std::vector<int> fwdLevelStart, bwdLevelStart;   // host: offsets of each level in fwdOrder / bwdOrder
    DArray<int> dFwdLevelStart, dBwdLevelStart;      // device copies
    // multicolour order (greedy, cells ascending): no two neighbours share a colour
    DArray<int> colour, colourOrder; std::vector<int> colourStart;
    void build(int nCells, const std::vector<int>& lower, const std::vector<int>& upper);
};

struct LduView {
    int n, nF;
    const int *l, *u, *loStart, *loFace, *ownStart;
    const double *d, *up, *lo;        // lo == up for symmetric matrices
    const int* colour;                // nullptr: exact (OpenFOAM cell order); else coloured sweeps
    // optional cache, indexed like loFace: loNb[k] = l[loFace[k]], loCoef[k] = lo[loFace[k]] (same values, no indirection)
    const int* loNb = nullptr;
    const double* loCoef = nullptr;
};
// coloured: Gauss-Seidel / DIC sweep colour by colour (the serial algorithm on the mesh renumbered by
// colour). Not bit-identical to OpenFOAM serial, but far fewer sequential steps.
inline LduView view(const LduAddr& a, const double* d, const double* up, const double* lo, bool coloured = false)
{
    return LduView{a.n, a.nF, a.l, a.u, a.loStart, a.loFace, a.ownStart, d, up, lo ? lo : up, coloured ? a.colour.p : nullptr};
}

// ---- exact element operations (OpenFOAM order)
__device__ inline double lduAmulRow(const LduView& A, const double* x, int c)
{
    double v = A.d[c] * x[c];
    for (int k = A.loStart[c]; k < A.loStart[c + 1]; ++k) { const int f = A.loFace[k]; v += A.lo[f] * x[A.l[f]]; }
    for (int f = A.ownStart[c]; f < A.ownStart[c + 1]; ++f) v += A.up[f] * x[A.u[f]];
    return v;
}
__device__ inline double lduResidualRow(const LduView& A, const double* x, const double* b, int c)
{
    double r = b[c] - A.d[c] * x[c];
    for (int k = A.loStart[c]; k < A.loStart[c + 1]; ++k) { const int f = A.loFace[k]; r -= A.lo[f] * x[A.l[f]]; }
    for (int f = A.ownStart[c]; f < A.ownStart[c + 1]; ++f) r -= A.up[f] * x[A.u[f]];
    return r;
}
// same operation order as lduResidualRow, reading the lower-face cache
__device__ inline double lduResidualRowCached(const LduView& A, const double* x, const double* b, int c)
{
    double r = b[c] - A.d[c] * x[c];
    for (int k = A.loStart[c]; k < A.loStart[c + 1]; ++k) r -= A.loCoef[k] * x[A.loNb[k]];
    for (int f = A.ownStart[c]; f < A.ownStart[c + 1]; ++f) r -= A.up[f] * x[A.u[f]];
    return r;
}
__device__ inline double lduSumARow(const LduView& A, int c)
{
    double s = A.d[c];
    for (int k = A.loStart[c]; k < A.loStart[c + 1]; ++k) s += A.lo[A.loFace[k]];
    for (int f = A.ownStart[c]; f < A.ownStart[c + 1]; ++f) s += A.up[f];
    return s;
}

// ---- wavefront execution
class Wavefront {
public:
    // forward: f(c) runs after all lower neighbours l(lo faces of c); backward: after all upper neighbours
    template<class F> void forward(const LduAddr& a, F f);
    template<class F> void backward(const LduAddr& a, F f);
    template<bool FWD, class F> void run(const LduAddr& a, F f);
    template<bool FWD, class F> void colours(const LduAddr& a, F f);   // colours ascending (FWD) / descending
};
Wavefront& WF();

// ---- operations (all on device, no host synchronisation)
void lduAmul(const LduView& A, const double* x, double* y);
void lduResidual(const LduView& A, const double* x, const double* b, double* r);
// OpenFOAM smoothers / preconditioners (bPrime, rA: work of size n)
void symGaussSeidel(const LduAddr& a, const LduView& A, double* psi, const double* b, double* bPrime, int nSweeps);
void gaussSeidel(const LduAddr& a, const LduView& A, double* psi, const double* b, double* bPrime, int nSweeps);
void dicReciprocalD(const LduAddr& a, const LduView& A, double* rD);            // DICPreconditioner::calcReciprocalD
void dicPrecondition(const LduAddr& a, const LduView& A, const double* rD, const double* r, double* w);
void dicSmooth(const LduAddr& a, const LduView& A, const double* rD, double* psi, const double* b, double* rA, int nSweeps);

// ---- solver controls / performance (lduMatrix::solver::readControls + solver-specific entries)
struct SolverCtl {
    std::string name = "smoothSolver";       // smoothSolver | GAMG | PCG | PBiCGStab
    std::string smoother = "symGaussSeidel"; // smoothSolver / GAMG
    std::string preconditioner = "DIC";      // PCG
    double tol = 1e-6, relTol = 0;
    int maxIter = 1000, minIter = 0, nSweeps = 1;
    // GAMG
    int nCellsInCoarsestLevel = 10, mergeLevels = 1, nPreSweeps = 0, nPostSweeps = 2, postSweepsLevelMultiplier = 1,
        maxPostSweeps = 4, nFinestSweeps = 2;
    bool cacheAgglomeration = true, interpolateCorrection = false, scaleCorrection = true, directSolveCoarsest = false;
    std::string agglomerator = "faceAreaPair";
    int chebyDegree = 3;              // polynomial degree per smoothing sweep
    double chebyRatio = 20;           // target interval [lambdaMax/ratio, lambdaMax]
};
struct Perf { double init = 0, fin = 0; int iters = 0; };
// solver performance and loop state, kept in device memory (no host synchronisation per solve)
struct SolveState { double nf, init, fin, wArA, wArAold, alpha; int iters, singular; };

} // namespace gf
