// momentum.cu: the momentum predictor (UEqn.H) and the pressure corrector (pEqn.H) of Simple. See simple.cuh.
#include "simple.cuh"
#include "fvops.cuh"

namespace gf {

// source += sign*V*fvc::surfaceIntegrate(ssf) for a vector surface field (3*nF, owner frame)
static void addSurfaceIntegral(const DM& m, const double* ssf, double sign, double* src)
{
    DM mm = m;
    forEach(m.nC, [=] __device__(long cell) {
        for (int c = 0; c < 3; ++c)
            src[size_t(c) * mm.nC + cell] += sign * (mm.V[cell] * (faceSum(mm, cell, ssf + size_t(c) * mm.nF, c) / mm.V[cell]));
    });
}
// t = nuEff*dev2(T(gradU)), gradU = a
__device__ static inline void devStress(const double a[9], double nuEff, double t[9])
{
    const double tr = a[0] + a[4] + a[8];
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) t[3 * i + j] = nuEff * (a[3 * j + i] - (i == j ? (2.0 / 3.0) * tr : 0.0));
}
// cmptAv of the vector internalCoeffs of boundary face j
__device__ static inline double cmptAv(const double* ic, int nB, int j) { return (ic[j] + ic[nB + j] + ic[2 * nB + j]) / 3.0; }
// boundary values of rAU and of the SIMPLEC rAtU (both extrapolated from the face cell)
__device__ static inline double boundaryRAU(double rAU) { return 1.0 / (1.0 / rAU); }
__device__ static inline double boundaryRAtU(double rAU, double H1) { return 1.0 / (1.0 / boundaryRAU(rAU) - H1); }

void Simple::momentumAndPressure()
{
    StageClock clock(timing, stageTime);
    DM mm = m;
    // ---- UEqn.H
    if (cfg.mrf) mrfCorrectBoundaryVelocity();
    // fvMatrix construction: U.boundaryField().updateCoeffs() (pressureInletOutletVelocity also evaluates)
    updateMixedVF(U);
    {
        FV v = view(U, m);
        forEach(m.nB, [=] __device__(long j) { if (v.kind[j] == BC_PIOV) piovEvaluate(mm, v, j); });
    }
    stage("S.U_mrfbc");
    gradField(U, gradU, gradUb);  // grad(U) per gradSchemes
    stage("S.gradU");
    clock.lap("U.grad");
    Matrix& M = MU;
    momentumEquation(M);
    stage("S.UEqn");
    clock.lap("U.assemble");
    momentumPredictorSolve(M);
    stage("S.U_pred");
    clock.lap("U.solve");
    // ---- pEqn.H (PIMPLE: nCorrectors times)
    const int nCorr = cfg.transient ? cfg.nCorr : 1;
    for (int corr = 0; corr < nCorr; ++corr) pressureCorrector(M, corr, nCorr, clock);
}

void Simple::momentumEquation(Matrix& M)
{
    DM mm = m; const int nC = m.nC;
    M.zero();
    momentumConvection(M);
    if (cfg.transient) ddt(M, 3, U0, U00, U000);
    // + MRF.DDt(U): source -= V*(Omega ^ U) in zone cells
    if (cfg.mrf) {
        double* src = M.source; const double* ui = U.in; const V3 omega = cfg.Omega;
        forEach(nC, [=] __device__(long c) {
            if (!mm.zone[c]) return;
            const V3 a = cross(omega, at(ui, nC, c));
            const double V = mm.V[c];
            src[c] -= V * a[0]; src[nC + c] -= V * a[1]; src[2 * nC + c] -= V * a[2];
        });
    }
    momentumStress(M);
    stage("S.UEqn_raw");
    relax(M, U, forThisCorrector(cfg.relaxU, cfg.relaxUFinal));
}

// fvm::div(phi, U): bounded Gauss linearUpwind grad(U), or LUST = 0.75 linear + 0.25 linearUpwind
// (implicit weights and explicit correction blended alike)
void Simple::momentumConvection(Matrix& M)
{
    DM mm = m; const int nC = m.nC, nI = m.nI, nF = m.nF;
    double* wts = wk1; const double* ph = phi;
    const double blendLin = cfg.lustU ? 0.75 : 0.0, blendLU = 1.0 - blendLin;
    forEach(nI, [=] __device__(long f) { wts[f] = blendLin * mm.w[f] + blendLU * (ph[f] >= 0 ? 1.0 : 0.0); });
    convectionUpwind(M, U, wts);
    // explicit correction: source -= V*surfaceIntegrate(phi*((Cf - C_up) & grad(U)_up))
    double* fc = fTmp; const double* g = gradU;
    forEach(nF, [=] __device__(long f) {
        if (f >= mm.nI) { for (int c = 0; c < 3; ++c) fc[c * mm.nF + f] = 0.0; return; }
        const int cu = ph[f] > 0 ? mm.own[f] : mm.nei[f];
        const bool nb = cu != mm.own[f];
        const double d0 = (nb ? mm.cfN(0, f) : mm.cfc(0, f)) - mm.cc(0, cu), d1 = (nb ? mm.cfN(1, f) : mm.cfc(1, f)) - mm.cc(1, cu), d2 = (nb ? mm.cfN(2, f) : mm.cfc(2, f)) - mm.cc(2, cu);
        for (int c = 0; c < 3; ++c) {
            const double corr = d0 * g[size_t(c) * nC + cu] + d1 * g[size_t(3 + c) * nC + cu] + d2 * g[size_t(6 + c) * nC + cu];
            fc[c * mm.nF + f] = ph[f] * (blendLU * corr) * (nb ? mm.sg(c, f) : 1.0);   // owner frame
        }
    });
    addSurfaceIntegral(m, fTmp, -1.0, M.source);
    if (cfg.boundedU) boundedSp(M);
}

// + divDevReff(U) = - fvc::div(nuEff*dev2(T(grad(U)))) - fvm::laplacian(nuEff, U)
void Simple::momentumStress(Matrix& M)
{
    DM mm = m; const int nC = m.nC, nB = m.nB, nF = m.nF;
    const double nu = cfg.nu;
    double* gMSf = sTmp; const double* ni = nut.in; const double* nb = nut.b;
    forEach(nF, [=] __device__(long f) {
        gMSf[f] = faceValue(mm, f, [&](int c) { return ni[c] + nu; }, [&](long j) { return nb[j] + nu; }) * mm.magSf[f];
    });
    laplacian(M, 0, U, gMSf, -1.0, false, gradU);
    // explicit stress divergence: source += V*fvc::div(nuEff*dev2(T(gradU)))
    double* fs = fTmp; const double* g = gradU; const double* gb = gradUb;
    forEach(nF, [=] __device__(long f) {
        // face tensor value of nuEff*dev2(T(gradU)), then Sf & tensor
        auto cellStress = [&](int c, double* t) { double a[9]; loadTensor(g, nC, c, a); devStress(a, ni[c] + nu, t); };
        double tf[9];
        if (f < mm.nI) {
            double tP[9], tN[9]; cellStress(mm.own[f], tP); cellStress(mm.nei[f], tN);
            for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) tN[3 * i + j] *= mm.sg(i, f) * mm.sg(j, f);
            for (int q = 0; q < 9; ++q) tf[q] = faceLerp(mm, f, tP[q], tN[q]);
        } else {
            const long j = f - mm.nI; double a[9]; loadTensor(gb, nB, j, a);
            devStress(a, nb[j] + nu, tf);
        }
        for (int c = 0; c < 3; ++c) fs[c * mm.nF + f] = mm.sf(0, f) * tf[c] + mm.sf(1, f) * tf[3 + c] + mm.sf(2, f) * tf[6 + c];
    });
    addSurfaceIntegral(m, fTmp, 1.0, M.source);
}

// momentum predictor: solve(UEqn == -grad(p))
void Simple::momentumPredictorSolve(Matrix& M)
{
    DM mm = m; const int nC = m.nC;
    gradField(p, wk3, fTmp3);  // grad(p)
    MU2.diag.copyFrom(M.diag); MU2.upper.copyFrom(M.upper); MU2.lower.copyFrom(M.lower); MU2.source.copyFrom(M.source);
    MU2.ic.copyFrom(M.ic); MU2.bc.copyFrom(M.bc);
    double* src = MU2.source; const double* gp = wk3;
    forEach(nC, [=] __device__(long c) { for (int q = 0; q < 3; ++q) src[q * nC + c] += mm.V[c] * (-gp[size_t(q) * nC + c]); });
    stage("S.UEqn_gp");
    const char* names[3] = {"Ux", "Uy", "Uz"};
    if (!cfg.transient || cfg.momentumPredictor) {
        for (int c = 0; c < 3; ++c) solveMatrix(MU2, U, c, forThisCorrector(cfg.solU, cfg.solUFinal), false, names[c]);
        evaluateBCs(U);  // U.correctBoundaryConditions()
    }
}

void Simple::pressureCorrector(Matrix& UEqn, int corr, int nCorr, StageClock& clock)
{
    computeRAUAndH(UEqn);
    stage("S.H");
    computeHbyA();
    stage("S.HbyA");
    computePhiHbyA();
    stage("S.phiHbyA");
    if (cfg.consistent) simplecCorrection(UEqn);
    const double* rq = cfg.consistent ? rAtU.p : rAU.p;   // the diffusivity of the pressure equation and the velocity corrector
    clock.lap("p.HbyA");
    solvePressureEquation(rq, corr, nCorr);
    stage("S.phi");
    clock.lap("p.solve");
    relaxPressure();
    stage("S.p_relaxed");
    correctVelocity(rq);
    stage("S.U");
    clock.lap("p.correct");
}

// rAU = 1/A and H = (boundaryDiagCmpt*psi + lduH(psi) + source + boundarySource)/V
void Simple::computeRAUAndH(Matrix& M)
{
    DM mm = m; const int nC = m.nC, nB = m.nB;
    // A = (diag + cmptAv(ic))/V
    double* ra = rAU; const double* dg = M.diag; const double* ic = M.ic;
    forEach(nC, [=] __device__(long c) {
        double D = dg[c];
        forBoundaryFaces(mm, c, [&](int, int j) { D += cmptAv(ic, nB, j); });
        ra[c] = 1.0 / (D / mm.V[c]);
    });
    double* H = Hcell; const double* up = M.upper; const double* lo = M.lower; const double* src = M.source; const double* bc = M.bc; const double* ui = U.in;
    forEach(nC, [=] __device__(long c) {
        for (int q = 0; q < 3; ++q) {
            double bd = 0.0;
            forBoundaryFaces(mm, c, [&](int, int j) { bd += ic[q * nB + j]; });
            bd = -bd;
            forBoundaryFaces(mm, c, [&](int, int j) { bd += cmptAv(ic, nB, j); });
            double h = bd * ui[q * nC + c];
            double lh = 0.0;
            forInternalFaces(mm, c, [&](int f, bool owner) {
                if (owner) lh -= up[f] * (mm.sg(q, f) * ui[q * nC + mm.nei[f]]); else lh -= lo[f] * (mm.sg(q, f) * ui[q * nC + mm.own[f]]);
            });
            h += lh + src[q * nC + c];
            forBoundaryFaces(mm, c, [&](int, int j) { h += bc[q * nB + j]; });
            H[q * nC + c] = h / mm.V[c];
        }
    });
}

// HbyA = rAU*H ; boundary: rAU_P*H_P, except non-assignable (fixed) U patches: U_b
void Simple::computeHbyA()
{
    DM mm = m; const int nC = m.nC, nB = m.nB;
    const double* ra = rAU; const double* H = Hcell;
    double* hb = HbyA; double* hbb = HbyAb; const double* ub = U.b; const int8_t* uk = U.kind;
    forEach(nC, [=] __device__(long c) { for (int q = 0; q < 3; ++q) hb[q * nC + c] = ra[c] * H[q * nC + c]; });
    forEach(nB, [=] __device__(long j) {
        const int P = mm.own[mm.nI + j];
        for (int q = 0; q < 3; ++q) hbb[q * nB + j] = (fixedLike(uk[j]) || uk[j] == BC_SLIPMOVE) ? ub[q * nB + j] : boundaryRAU(ra[P]) * H[q * nC + P];
    });
}

// phiHbyA = flux(HbyA), + ddtCorr when transient, MRF.makeRelative
void Simple::computePhiHbyA()
{
    DM mm = m; const int nF = m.nF;
    const double* hb = HbyA; const double* hbb = HbyAb; const double* ra = rAU;
    double* ph2 = phiHbyA;
    forEach(nF, [=] __device__(long f) { ph2[f] = faceFlux(mm, f, hb, hbb); });
    stage("S.phiHbyA_abs");
    if (cfg.transient) {
        // + MRF.zeroFilter(interpolate(rAU)*fvc::ddtCorr(U, phi))
        const double* dd = ddtFlux; const bool mrf = cfg.mrf;
        forEach(nF, [=] __device__(long f) {
            if (mrf && mm.mrfFace[f] != 0) return;
            const double r = faceValue(mm, f, [&](int c) { return ra[c]; }, [&](long) { return ra[mm.own[f]]; });
            ph2[f] += r * dd[f];
        });
    }
    if (cfg.mrf) {
        const V3 omega = cfg.Omega, origin = cfg.origin;
        forEach(nF, [=] __device__(long f) {
            if (mm.mrfFace[f] != 1) return;
            if (f >= mm.nI) { ph2[f] = 0.0; return; }
            const V3 w = cross(omega, sub(mm.faceCentre(f), origin));
            ph2[f] -= w[0] * mm.sf(0, f) + w[1] * mm.sf(1, f) + w[2] * mm.sf(2, f);
        });
    }
}

// SIMPLEC (simple.consistent()): rAtU = 1/(1/rAU - H1);
//   phiHbyA += interpolate(rAtU - rAU)*snGrad(p)*magSf;  HbyA -= (rAU - rAtU)*grad(p)
// H1 = -sum(off-diagonals)/V of the relaxed momentum matrix. p is unchanged since the momentum predictor,
// so wk3 still holds grad(p) (Gauss linear).
void Simple::simplecCorrection(Matrix& M)
{
    DM mm = m; const int nC = m.nC, nF = m.nF;
    const bool of13 = cfg.moving;   // OpenFOAM-13: rAtU = 1/max(1/rAU - H1, 0.1/rAU)
    const double* ra = rAU; const double* up = M.upper; const double* lo = M.lower;
    double* rt = rAtU; double* h1 = H1c;
    forEach(nC, [=] __device__(long c) {
        double s = 0.0;
        forInternalFaces(mm, c, [&](int f, bool owner) { s -= owner ? up[f] : lo[f]; });
        h1[c] = s / mm.V[c];
        if (of13) h1[c] = fmin(h1[c], 0.9 / ra[c]);     // the same limit, applied to H1
        rt[c] = 1.0 / (1.0 / ra[c] - h1[c]);
    });
    stage("S.rAtU");
    const double* gp0 = wk3; const double* pin = p.in; FV pv = view(p, m); const double lc = cfg.snGradLimit;
    double* ph2 = phiHbyA; double* hb = HbyA;
    forEach(nF, [=] __device__(long f) {
        double sg, d;
        if (f < mm.nI) {
            const int P = mm.own[f], N = mm.nei[f];
            const double un = mm.ndc[f] * (pin[N] - pin[P]);   // uncorrected snGrad (nonOrthDeltaCoeffs)
            double corr = 0.0;
            for (int dd = 0; dd < 3; ++dd) { const double gN = mm.sg(dd, f) * gp0[dd * nC + N]; corr += mm.cv[dd * mm.nF + f] * faceLerp(mm, f, gp0[dd * nC + P], gN); }
            const double lim = lc < 0 ? 1.0 : fmin(lc * fabs(un) / ((1 - lc) * fabs(corr) + SMALL), 1.0);
            sg = un + lim * corr;
            d = faceLerp(mm, f, rt[P] - ra[P], rt[N] - ra[N]);
        } else {
            const int j = int(f) - mm.nI, P = mm.own[f];
            sg = bcSnGrad(mm, pv, 0, j);
            d = boundaryRAtU(ra[P], h1[P]) - boundaryRAU(ra[P]);       // rAtU_b - rAU_b
        }
        ph2[f] += d * sg * mm.magSf[f];
    });
    forEach(nC, [=] __device__(long c) { const double dr = ra[c] - rt[c]; for (int q = 0; q < 3; ++q) hb[q * nC + c] -= dr * gp0[size_t(q) * nC + c]; });
    stage("S.simplec");
}

// p boundary update (fvMatrix construction): totalPressure p0 - 0.5*neg(phi)*|U_b|^2
void Simple::updateTotalPressure()
{
    const int nB = m.nB, nI = m.nI;
    double* pb = p.b; const double* pr = p.ref; const int8_t* pk = p.kind; const double* ph = phi; const double* ubb = U.b;
    forEach(nB, [=] __device__(long j) {
        if (pk[j] != BC_TOTALP) return;
        const double u0 = ubb[j], u1 = ubb[nB + j], u2 = ubb[2 * nB + j];
        pb[j] = pr[j] - 0.5 * (ph[nI + j] < 0 ? 1.0 : 0.0) * (u0 * u0 + u1 * u1 + u2 * u2);
    });
}

// laplacian(rAU, p) == div(phiHbyA) with its non-orthogonal correctors, then phi = phiHbyA - pEqn.flux()
// the change of p in the same solve of the previous time step
float* Simple::pressureGuess(const SolverCtl& ctl)
{
    if (!cfg.transient || !ctl.cycleGuess) return nullptr;
    const size_t i = nPSolves++;
    if (pGuess.size() <= i) pGuess.resize(i + 1);
    if (pGuess[i].n == 0) { pGuess[i].alloc(m.nC); pGuess[i].zero(); }
    return pGuess[i];
}

void Simple::solvePressureEquation(const double* rq, int corr, int nCorr)
{
    DM mm = m; const int nC = m.nC, nF = m.nF;
    const bool simplec = cfg.consistent;
    const double* ra = rAU; const double* h1 = H1c;
    // gammaMagSf for laplacian(rAU, p): interpolate(rAU) (boundary rAU_b = 1/A_P, SIMPLEC: rAtU_b)
    double* gMSf = sTmp;
    forEach(nF, [=] __device__(long f) {
        const double g = faceValue(mm, f, [&](int c) { return rq[c]; },
                                   [&](long) { const int P = mm.own[f]; return simplec ? boundaryRAtU(ra[P], h1[P]) : boundaryRAU(ra[P]); });
        gMSf[f] = g * mm.magSf[f];
    });
    // div(phiHbyA)
    surfaceIntegrate(phiHbyA, wk4);
    for (int nc = 0; nc <= cfg.nNonOrth; ++nc) {
        if (nc == 0) stage("S.p_bc");  // (reference dump is taken before the totalPressure update)
        updateTotalPressure();
        gradField(p, wk3, fTmp3);  // grad(p) for the correction
        Mp.zero();
        laplacian(Mp, 0, p, gMSf, 1.0, true, wk3);
        double* srcp = Mp.source; const double* dv = wk4;
        forEach(nC, [=] __device__(long c) { srcp[c] += mm.V[c] * dv[c]; });
        stage(("S.pEqn" + std::to_string(nc)).c_str());
        // Non-orthogonal corrections change the explicit source, not the
        // Laplacian coefficients: rAU, phi and boundary value fractions are
        // fixed throughout this loop. Reuse matrix-dependent factors;
        // GAMG still advances its alternating agglomeration direction.
        const bool finalP = cfg.transient && finalOuter && corr == nCorr - 1 && nc == cfg.nNonOrth;
        const SolverCtl& ctl = finalP ? cfg.solPFinal : cfg.solP;
        ofs.guess = pressureGuess(ctl);
        solveMatrix(Mp, p, 0, ctl, true, "p", nc > 0 && !finalP);
        ofs.guess = nullptr;
        evaluateBCs(p);
        stage(("S.p" + std::to_string(nc)).c_str());
    }
    subtractMatrixFlux(m, Mp, p.in, phiHbyA, phi);
}

// p.relax()
void Simple::relaxPressure()
{
    const int nC = m.nC, nB = m.nB;
    double *pi = p.in, *pb = p.b; const double *qi = pPrevIn, *qb = pPrevB; const double a = forThisCorrector(cfg.relaxP, cfg.relaxPFinal);
    forEach(nC, [=] __device__(long c) { pi[c] = qi[c] + a * (pi[c] - qi[c]); });
    forEach(nB, [=] __device__(long j) { pb[j] = qb[j] + a * (pb[j] - qb[j]); });
}

// U = HbyA - rAU*grad(p); U.correctBoundaryConditions() (updateCoeffs with the new phi)
void Simple::correctVelocity(const double* rq)
{
    const int nC = m.nC, nF = m.nF;
    gradField(p, wk3, fTmp3);
    stage("S.gradp");
    double* ui = U.in; const double* gp = wk3; const double* hb = HbyA;
    forEach(nC, [=] __device__(long c) { for (int q = 0; q < 3; ++q) ui[q * nC + c] = hb[q * nC + c] - rq[c] * gp[size_t(q) * nC + c]; });
    updateMixedVF(U); evaluateBCs(U);
    // moving mesh: the pressure equation works on the absolute flux. fvc::correctUf, then fvc::makeRelative
    if (cfg.moving) {
        makeFaceVelocity();
        double* ph = phi; const double* mf = meshPhi;
        forEach(nF, [=] __device__(long f) { ph[f] -= mf[f]; });
    }
}

} // namespace gf
