// fvops.cuh: finite-volume operators shared by the flow solvers (Simple) and potential flow (potential.cu).
#pragma once
#include "fvcore.cuh"

namespace gf {

// OpenFOAM leastSquaresVectors: inverse dd tensor (6/cell), owner / neighbour vectors (3/face)
void leastSquaresVectors(const DM& m, DArray<double>& lsInv, DArray<double>& lsP, DArray<double>& lsN);

// Gradient of component c of F (Gauss linear or leastSquares), optionally cellLimited<minmod> 1.
// Output: internal gi[(i*ldc + col)*nC + cell], boundary gb[(i*ldc + col)*nB + j], i = direction.
void gradComponent(const DM& m, const FV& F, int c, GradSpec gs, const double* lsP, const double* lsN,
                   double* gi, double* gb, int col, int ldc, const int* cells = nullptr, long nCells = 0);   // cells: only in these

// fvm::laplacian(gamma, F) added to M with `sign`; see fvops.cu. ffc: nComp*nF scratch.
void fvmLaplacian(const DM& m, Matrix& M, int comp0, Field& F, const double* gammaMagSf, double sign, bool storeFFC,
                  const double* gradIn, double snGradLimit, double* ffc);

// fvc::surfaceIntegrate: (sum_own ssf - sum_nei ssf + sum_bnd ssf)/V, face order per cell
void surfaceIntegrate(const DM& m, const double* ssf, double* out);

// component c of M for a segregated solve: d = diag + internalCoeffs_c, b = source_c + boundaryCoeffs_c
void segregatedSystem(const DM& m, const Matrix& M, int c, double* d, double* b);

// out = from - M.flux(psi), M symmetric with a stored faceFluxCorrection (pressure equations); out may be `from`
void subtractMatrixFlux(const DM& m, const Matrix& M, const double* psi, const double* from, double* out);

} // namespace gf
