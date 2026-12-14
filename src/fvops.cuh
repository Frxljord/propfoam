// fvops.cuh: finite-volume operators shared by the flow solvers (simple.cu) and potential flow (potential.cu).
#pragma once
#include "fvcore.cuh"

namespace gf {

// OpenFOAM leastSquaresVectors: inverse dd tensor (6/cell), owner / neighbour vectors (3/face)
void leastSquaresVectors(const DM& m, DArray<double>& lsInv, DArray<double>& lsP, DArray<double>& lsN);

// Gradient of component c of F (Gauss linear or leastSquares), optionally cellLimited<minmod> 1.
// Output: internal gi[(i*ldc + col)*nC + cell], boundary gb[(i*ldc + col)*nB + j], i = direction.
void gradComponent(const DM& m, const FV& F, int c, GradSpec gs, const double* lsP, const double* lsN,
                   double* gi, double* gb, int col, int ldc);

// fvm::laplacian(gamma, F) added to M with `sign`; see fvops.cu. ffc: nComp*nF scratch.
void fvmLaplacian(const DM& m, Matrix& M, int comp0, Field& F, const double* gammaMagSf, double sign, bool storeFFC,
                  const double* gradIn, double snGradLimit, double* ffc);

} // namespace gf
