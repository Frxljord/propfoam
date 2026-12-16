// fvops.cu: see fvops.cuh.
#include "fvops.cuh"

namespace gf {

// ---- leastSquaresVectors (OpenFOAM leastSquaresVectors::calcLeastSquaresVectors, 3-D, no coupled patches)
// d-vector: C[nei] - C[own] on internal faces, patch-normal delta n*(n & (Cf - Cn)) on boundary faces.
__device__ inline void lsDelta(const DM& mm, long f, double* d)
{
    const int P = mm.own[f];
    if (f < mm.nI) { for (int k = 0; k < 3; ++k) d[k] = mm.ccN(k, f) - mm.cc(k, P); }
    else {
        const double n0 = mm.nf(0, f), n1 = mm.nf(1, f), n2 = mm.nf(2, f);
        const double dn = n0 * (mm.cfc(0, f) - mm.cc(0, P)) + n1 * (mm.cfc(1, f) - mm.cc(1, P)) + n2 * (mm.cfc(2, f) - mm.cc(2, P));
        d[0] = n0 * dn; d[1] = n1 * dn; d[2] = n2 * dn;
    }
}
void leastSquaresVectors(const DM& m, DArray<double>& lsInv, DArray<double>& lsP, DArray<double>& lsN)
{
    DM mm = m; const int nC = m.nC, nF = m.nF;
    lsInv.alloc(6 * size_t(nC)); lsP.alloc(3 * size_t(nF)); lsN.alloc(3 * size_t(nF));
    double* inv = lsInv; double *pv = lsP, *nv = lsN;
    forEach(nC, [=] __device__(long c) {
        double xx = 0, xy = 0, xz = 0, yy = 0, yz = 0, zz = 0;
        for (int k = mm.cfs[c]; k < mm.cfs[c + 1]; ++k) {
            const int f = mm.cf[k]; double d[3]; lsDelta(mm, f, d);
            if (f < mm.nI && mm.own[f] != c) for (int q = 0; q < 3; ++q) d[q] *= mm.sg(q, f);
            const double mag2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2], fb = mm.magSf[f] / mag2;
            const double wx = f < mm.nI ? (mm.own[f] == c ? (1 - mm.w[f]) : mm.w[f]) : 1.0;
            xx += wx * (fb * (d[0] * d[0])); xy += wx * (fb * (d[0] * d[1])); xz += wx * (fb * (d[0] * d[2]));
            yy += wx * (fb * (d[1] * d[1])); yz += wx * (fb * (d[1] * d[2])); zz += wx * (fb * (d[2] * d[2]));
        }
        const double det = xx * yy * zz + xy * yz * xz + xz * xy * yz - xx * yz * yz - xy * xy * zz - xz * yy * xz;
        inv[0 * size_t(nC) + c] = (yy * zz - yz * yz) / det; inv[1 * size_t(nC) + c] = (xz * yz - xy * zz) / det; inv[2 * size_t(nC) + c] = (xy * yz - yy * xz) / det;
        inv[3 * size_t(nC) + c] = (xx * zz - xz * xz) / det; inv[4 * size_t(nC) + c] = (xy * xz - xx * yz) / det; inv[5 * size_t(nC) + c] = (xx * yy - xy * xy) / det;
    });
    const double* iv = lsInv;
    forEach(nF, [=] __device__(long f) {
        double d[3]; lsDelta(mm, f, d);
        const double fb = mm.magSf[f] / (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        auto dot = [&](int c, double* r) {   // invDd[c] & d  (symmTensor xx xy xz yy yz zz)
            r[0] = iv[0 * size_t(nC) + c] * d[0] + iv[1 * size_t(nC) + c] * d[1] + iv[2 * size_t(nC) + c] * d[2];
            r[1] = iv[1 * size_t(nC) + c] * d[0] + iv[3 * size_t(nC) + c] * d[1] + iv[4 * size_t(nC) + c] * d[2];
            r[2] = iv[2 * size_t(nC) + c] * d[0] + iv[4 * size_t(nC) + c] * d[1] + iv[5 * size_t(nC) + c] * d[2];
        };
        double a[3]; dot(mm.own[f], a);
        if (f < mm.nI) {
            for (int k = 0; k < 3; ++k) d[k] *= mm.sg(k, f);
            double b[3]; dot(mm.nei[f], b);
            for (int k = 0; k < 3; ++k) { pv[size_t(k) * mm.nF + f] = (1 - mm.w[f]) * fb * a[k]; nv[size_t(k) * mm.nF + f] = -mm.w[f] * fb * b[k]; }
        } else for (int k = 0; k < 3; ++k) pv[size_t(k) * mm.nF + f] = fb * a[k];
    });
}

// Gradient of component c of F (Gauss linear or leastSquares), optionally cellLimited<minmod> 1 (cellLimitedGrad::calcGrad).
// Output: internal gi[(i*ldc + col)*nC + cell], boundary gb[(i*ldc + col)*nB + j], i = direction.
void gradComponent(const DM& m, const FV& F, int c, GradSpec gs, const double* lP, const double* lN, double* gi, double* gb, int col, int ldc, const int* cells, long nCells)
{
    DM mm = m;
    const int nC = m.nC, nB = m.nB;
    const bool limited = gs.limited, lsq = gs.base == 1;
    const bool vec = F.nComp == 3;   // a vector component changes sign across the periodic boundary
    forEach(cells ? nCells : nC, [=] __device__(long i_) {
        const long cell = cells ? cells[i_] : i_;
        double g[3] = {0, 0, 0};
        const double* vin = F.in + size_t(c) * nC; const double* vb = F.b + size_t(c) * nB;
        if (lsq) {   // leastSquaresGrad::calcGrad, faces in OpenFOAM order (internal by index, then boundary)
            const double vc = vin[cell];
            for (int k = mm.cfs[cell]; k < mm.cfs[cell + 1]; ++k) {
                const int f = mm.cf[k];
                if (f < mm.nI) {
                    const double s = vec ? mm.sg(c, f) : 1.0;
                    const double dv = mm.own[f] == cell ? s * vin[mm.nei[f]] - vin[mm.own[f]] : vin[mm.nei[f]] - s * vin[mm.own[f]];
                    if (mm.own[f] == cell) for (int d = 0; d < 3; ++d) g[d] += lP[size_t(d) * mm.nF + f] * dv;
                    else for (int d = 0; d < 3; ++d) g[d] -= lN[size_t(d) * mm.nF + f] * dv;
                } else { const double dv = vb[f - mm.nI] - vc; for (int d = 0; d < 3; ++d) g[d] += lP[size_t(d) * mm.nF + f] * dv; }
            }
        } else {
        // one pass over the faces: the Gauss gradient and (for the limiter) the neighbour extrema, since each face
        // value is loaded anyway. The accumulation order per component is unchanged.
        for (int k = mm.cfs[cell]; k < mm.cfs[cell + 1]; ++k) {
            const int f = mm.cf[k];
            const bool plus = f >= mm.nI || mm.own[f] == cell;
            double ssf;
            if (f < mm.nI) {
                const double s = vec ? mm.sg(c, f) : 1.0;
                const double P = vin[mm.own[f]], N = s * vin[mm.nei[f]]; ssf = mm.w[f] * (P - N) + N;
                if (!plus) ssf *= s;
            } else ssf = vb[f - mm.nI];
            for (int d = 0; d < 3; ++d) { if (plus) g[d] += mm.sf(d, f) * ssf; else g[d] -= mm.sg(d, f) * mm.sf(d, f) * ssf; }
        }
        for (int d = 0; d < 3; ++d) g[d] /= mm.V[cell];
        }
        if (limited) {
            const double vc = vin[cell];
            double mx = vc, mn = vc;
            for (int k = mm.cfs[cell]; k < mm.cfs[cell + 1]; ++k) {
                const int f = mm.cf[k];
                const double o = f < mm.nI ? (vec ? mm.sg(c, f) : 1.0) * (mm.own[f] == cell ? vin[mm.nei[f]] : vin[mm.own[f]]) : vb[f - mm.nI];
                mx = fmax(mx, o); mn = fmin(mn, o);
            }
            mx -= vc; mn -= vc;
            double lim = 1.0;
            for (int k = mm.cfs[cell]; k < mm.cfs[cell + 1]; ++k) {
                const int f = mm.cf[k];
                const bool nb = f < mm.nI && mm.own[f] != cell;
                double ex = 0.0;
                for (int d = 0; d < 3; ++d) ex += ((nb ? mm.cfN(d, f) : mm.cfc(d, f)) - mm.cc(d, cell)) * g[d];
                double r;
                if (ex > SMALL) r = mx / ex; else if (ex < -SMALL) r = mn / ex; else continue;
                lim = fmin(lim, fmin(r, 1.0));
            }
            for (int d = 0; d < 3; ++d) g[d] *= lim;
        }
        for (int d = 0; d < 3; ++d) gi[size_t(d * ldc + col) * nC + cell] = g[d];
    });
    // boundary: extrapolated + n*(snGrad - n & g)
    forEach(nB, [=] __device__(long j) {
        const int f = mm.nI + int(j), P = mm.own[f];
        const double n0 = mm.nf(0, f), n1 = mm.nf(1, f), n2 = mm.nf(2, f);
        const double g0 = gi[size_t(0 * ldc + col) * nC + P], g1 = gi[size_t(1 * ldc + col) * nC + P], g2 = gi[size_t(2 * ldc + col) * nC + P];
        const double corr = bcSnGrad(mm, F, c, int(j)) - (n0 * g0 + n1 * g1 + n2 * g2);
        gb[size_t(0 * ldc + col) * nB + j] = g0 + n0 * corr;
        gb[size_t(1 * ldc + col) * nB + j] = g1 + n1 * corr;
        gb[size_t(2 * ldc + col) * nB + j] = g2 + n2 * corr;
    });
}

// fvm::laplacian(gamma, F) (gaussLaplacianScheme, scalar gamma, limited corrected snGrad) added with `sign`
// ffc: nc*nF scratch. gammaMagSf: nF face values (internal + boundary). gradIn: gradient (ldc = nComp) used by the correction.
void fvmLaplacian(const DM& m, Matrix& M, int comp0, Field& F, const double* gMSf, double sign, bool storeFFC, const double* gradIn,
                  double snGradLimit, double* ffc)
{
    DM mm = m; FV v = view(F, m);
    const int nc = F.nComp, nC = m.nC, nB = m.nB, nI = m.nI;
    const double lc = snGradLimit;
    double* up = M.upper; double* lo = M.asym ? M.lower.p : nullptr; double* dg = M.diag;
    // off-diagonals and negSumDiag in one cell-parallel pass: each internal face is written once, by its owner
    // (up/lo), while the diagonal sums every internal face of the cell in cfs order, as before
    forEach(nC, [=] __device__(long c) {
        double s = 0.0;
        for (int k = mm.cfs[c]; k < mm.cfs[c + 1]; ++k) {
            const int f = mm.cf[k];
            if (f >= mm.nI) continue;
            const double u = mm.ndc[f] * gMSf[f];
            s -= u;
            if (mm.own[f] == c) { up[f] += sign * u; if (lo) lo[f] += sign * u; }
        }
        dg[c] += sign * s;
    });
    // boundary coefficients
    double* ic = M.ic; double* bc = M.bc;
    forEach(nB, [=] __device__(long j) {
        const double pg = gMSf[nI + j];
        for (int c = 0; c < nc; ++c) {
            double gic, gbc; bcGradCoeffs(mm, v, c, int(j), gic, gbc);
            ic[(comp0 + c) * nB + j] += sign * (pg * gic);
            bc[(comp0 + c) * nB + j] += sign * (-pg * gbc);
        }
    });
    // explicit limited non-orthogonal correction: faceFlux corr = gammaMagSf * limiter * (cv & interp(grad))
    forEach(nI, [=] __device__(long f) {
        const int P = mm.own[f], N = mm.nei[f];
        double corr[3], cm2 = 0.0, un2 = 0.0;
        for (int c = 0; c < nc; ++c) {
            double s = 0.0;
            for (int d = 0; d < 3; ++d) {
                const double sc = nc == 3 ? mm.sg(c, f) : 1.0;
                const double gP = gradIn[size_t(d * nc + c) * nC + P], gN = mm.sg(d, f) * sc * gradIn[size_t(d * nc + c) * nC + N];
                s += mm.cv[d * mm.nF + f] * (mm.w[f] * (gP - gN) + gN);
            }
            corr[c] = s; cm2 += s * s;
            const double sg = mm.ndc[f] * ((nc == 3 ? mm.sg(c, f) : 1.0) * v.I(c, N) - v.I(c, P)); un2 += sg * sg;
        }
        const double lim = lc < 0 ? 1.0 : fmin(lc * sqrt(un2) / ((1 - lc) * sqrt(cm2) + SMALL), 1.0);   // lc < 0: plain 'corrected'
        for (int c = 0; c < nc; ++c) ffc[size_t(c) * mm.nF + f] = gMSf[f] * (lim * corr[c]);
    });
    forEach(nB, [=] __device__(long j) { for (int c = 0; c < nc; ++c) ffc[size_t(c) * mm.nF + nI + j] = 0.0; });
    double* src = M.source;
    for (int c = 0; c < nc; ++c) {
        const double* fc = ffc + size_t(c) * m.nF;
        forEach(nC, [=] __device__(long cell) {
            const double s = faceSum(mm, cell, fc, nc == 3 ? c : -1);
            src[(comp0 + c) * nC + cell] -= sign * (mm.V[cell] * (s / mm.V[cell]));
        });
    }
    if (storeFFC) { if (M.ffc.n != size_t(nI)) M.ffc.alloc(nI); CK(cudaMemcpyAsync(M.ffc.p, ffc, sizeof(double) * nI, cudaMemcpyDeviceToDevice, curStream())); }
}

void surfaceIntegrate(const DM& m, const double* ssf, double* out)
{
    DM mm = m;
    forEach(m.nC, [=] __device__(long c) { out[c] = faceSum(mm, c, ssf) / mm.V[c]; });
}

void segregatedSystem(const DM& m, const Matrix& M, int c, double* d, double* b)
{
    DM mm = m; const int nC = m.nC, nB = m.nB;
    const double *dg = M.diag, *ic = M.ic, *bc = M.bc, *src = M.source;
    forEach(nC, [=] __device__(long cell) {
        double dd = dg[cell], bb = src[c * nC + cell];
        forBoundaryFaces(mm, cell, [&](int, int j) {   // boundary faces in patch order (addBoundaryDiag/Source)
            dd += ic[c * nB + j]; bb += bc[c * nB + j];
        });
        d[cell] = dd; b[cell] = bb;
    });
}

void subtractMatrixFlux(const DM& m, const Matrix& M, const double* psi, const double* from, double* out)
{
    DM mm = m;
    const double *up = M.upper, *ic = M.ic, *bc = M.bc, *ffc = M.ffc;
    forEach(m.nF, [=] __device__(long f) {
        double fl;
        if (f < mm.nI) fl = up[f] * psi[mm.nei[f]] - up[f] * psi[mm.own[f]] + ffc[f];
        else { const long j = f - mm.nI; fl = ic[j] * psi[mm.own[f]] - bc[j]; }
        out[f] = from[f] - fl;
    });
}

} // namespace gf
