// fast.cuh: single-precision geometry, adjacency and gradients of the mixed-precision assembly (fast.cu).
#pragma once
#include "fvcore.cuh"

namespace gf {

// Per cell-face entry k (cfs[c] <= k < cfs[c+1]), everything in the frame of the cell:
//   nb[k]  neighbour cell (| CYC across the periodic boundary), or ~j for boundary face j
//   fs[k]  2*face + (1 if the cell is the face's neighbour)
//   G      gradient vector: grad(x)_c = sum_k G_k (x_nb - x_c), for Gauss linear and leastSquares alike
//   D      face centre - cell centre
struct FastView {
    static constexpr int CYC = 1 << 30;
    const int *nb, *fs;
    const int16_t* off;                 // neighbour cell - cell; FAR: look in nb; 0 for boundary faces (whose coefficient is 0)
    static constexpr int FAR = INT16_MIN;
    const float *D;
    const float *Sf, *cv, *dP, *dN;     // 3 per face: area and non-orthogonal correction vectors; face centre - owner / neighbour centre
    const float *w, *ndc, *magSf;       // per face
    const int *bc, *bcs, *bcj; int nBc; // cells with boundary faces, CSR of their boundary faces
};
struct FastData {
    DArray<int> nb, fs, bc, bcs, bcj; DArray<int16_t> off;
    DArray<float> G[2], D, Sf, cv, dP, dN, w, ndc, magSf;       // G[0] Gauss, G[1] leastSquares (only if used)
    DArray<float> gU, gUb, gP, gPb, g1, g1b, gO, gOb, nw, nwb, fc, fk;  // gradients: AoS, g[(3*nc)*cell + nc*direction + component]
    DArray<double> rowSum;
    DArray<int8_t> omegaWall;                   // cells with an omegaWallFunction face
    // linear system of the mixed-precision smoother: rows over the cell-face entries, right-hand side AoS per component
    DArray<float> lu;                           // momentum: {lower, upper} per internal face
    DArray<double> mrfFlux;                     // (Omega x r) & Sf on the internal faces of the MRF zone, else 0
    DArray<float> o, iD, e, r; DArray<double> d, b, sums;
    GraphCache<std::tuple<const void*, const void*, const void*>> graphs;   // smoother loops, when the iteration is not captured as a whole
    bool gUCached = false, gPCached = false;   // gradient of the current U / p left by the previous iteration
    bool cacheU = true;
    FastView view() const { return {nb, fs, off, D, Sf, cv, dP, dN, w, ndc, magSf, bc, bcs, bcj, int(bc.n)}; }
};

} // namespace gf
