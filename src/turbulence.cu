// turbulence.cu: kOmegaSSTBase::correct() (with the IDDES length scale) and kOmegaSSTGamma::correctGammaInt()
// of Simple, and the nut boundary conditions. See simple.cuh.
#include "simple.cuh"

#include <algorithm>
#include <cmath>

namespace gf {

__device__ static inline double magSqrSymm(const double* t)  // magSqr(symm(T)), tensor t[9]
{
    const double xx = t[0], yy = t[4], zz = t[8];
    const double xy = 0.5 * (t[1] + t[3]), xz = 0.5 * (t[2] + t[6]), yz = 0.5 * (t[5] + t[7]);
    return xx * xx + 2 * (xy * xy) + 2 * (xz * xz) + yy * yy + 2 * (yz * yz) + zz * zz;
}
__device__ static inline double magSqrSkew(const double* t)
{
    double s = 0.0;
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) { const double a = 0.5 * (t[3 * i + j] - t[3 * j + i]); s += a * a; }
    return s;
}
// S2 = 2*magSqr(symm(grad(U))) of element i of the tensor field g
__device__ static inline double strainS2(const double* g, size_t n, long i)
{
    double t[9]; loadTensor(g, n, i, t);
    return 2 * magSqrSymm(t);
}
// a & b of element i of two vector fields
__device__ static inline double dot3(const double* a, const double* b, size_t n, long i)
{
    return a[i] * b[i] + a[n + i] * b[n + i] + a[2 * n + i] * b[2 * n + i];
}
// g /= max(|g|, SMALL) for element i of a vector field
__device__ static inline void normalise3(double* g, size_t n, long i)
{
    const double a = g[i], b = g[n + i], d = g[2 * n + i];
    const double mg = fmax(sqrt(a * a + b * b + d * d), SMALL);
    g[i] = a / mg; g[n + i] = b / mg; g[2 * n + i] = d / mg;
}
__device__ static inline bool hasOmegaWallFace(const DM& m, const int8_t* omegaKind, long c)
{
    bool wall = false;
    forBoundaryFaces(m, c, [&](int, int j) { if (omegaKind[j] == BC_OMEGAWF) wall = true; });
    return wall;
}

SST Simple::sst() const
{
    return SST{cfg.alphaK1, cfg.alphaK2, cfg.alphaOmega1, cfg.alphaOmega2, cfg.gamma1, cfg.gamma2, cfg.beta1, cfg.beta2, cfg.betaStar, cfg.a1, cfg.b1, cfg.c1, cfg.nu, cfg.transition};
}

// ===================================================================== nut
void Simple::correctNutInitial()
{
    gradField(U, gradU, gradUb);
    const int nC = m.nC, nB = m.nB;
    const double *gi = gradU, *gb = gradUb; double *s2 = S2, *s2b = S2b;
    forEach(nC, [=] __device__(long c) { s2[c] = strainS2(gi, nC, c); });
    forEach(nB, [=] __device__(long j) { s2b[j] = strainS2(gb, nB, j); });
    correctNut(S2, S2b);
}

// kOmegaSST::correctNut(S2), then the nut wall functions
void Simple::correctNut(const double* s2, const double* s2b)
{
    const int nC = m.nC, nB = m.nB;
    const SST s = sst();
    const double *ki = k.in, *kb = k.b, *oi = omega.in, *ob = omega.b, *yi = yF.in, *ybb = yF.b;
    double *ni = nut.in, *nb = nut.b; const int8_t* nk = nut.kind;
    forEach(nC, [=] __device__(long c) { ni[c] = s.nut(ki[c], oi[c], yi[c], s2[c]); });
    forEach(nB, [=] __device__(long j) {
        if (nk[j] == BC_NUTSPALDING) return;   // the wall function starts from its own value
        nb[j] = nk[j] == BC_NUTLOWRE ? 0.0 : s.nut(kb[j], ob[j], ybb[j], s2b[j]);
    });
    correctNutWall();
}

// nutUSpaldingWallFunction::calcNut: Newton iteration for u_tau on Spalding's law, seeded with the current nut
void Simple::correctNutWall()
{
    DM mm = m; const int nC = m.nC, nB = m.nB;
    const double *ui = U.in, *ub = U.b; double* nb = nut.b; const int8_t* nk = nut.kind;
    const double nu = cfg.nu, kap = cfg.nutKappa, E = cfg.nutE;
    forEach(nB, [=] __device__(long j) {
        if (nk[j] != BC_NUTSPALDING) return;
        const int f = mm.nI + int(j), P = mm.own[f];
        const double d0 = ui[P] - ub[j], d1 = ui[nC + P] - ub[nB + j], d2 = ui[2 * nC + P] - ub[2 * nB + j];
        const double magUp = sqrt(d0 * d0 + d1 * d1 + d2 * d2), magGradU = mm.dc[f] * magUp, y = mm.nwy[j];
        double ut = sqrt((nb[j] + nu) * magGradU), uTau = 0.0;
        if (ut > ROOTVSMALL) {
            int it = 0; double err;
            do {
                const double kUu = fmin(kap * magUp / ut, 50.0), fkUu = exp(kUu) - 1 - kUu * (1 + 0.5 * kUu);
                const double fn = -ut * y / nu + magUp / ut + 1.0 / E * (fkUu - 1.0 / 6.0 * kUu * (kUu * kUu));
                const double df = y / nu + magUp / (ut * ut) + 1.0 / E * kUu * fkUu / ut;
                const double un = ut + fn / df;
                err = fabs((ut - un) / ut);
                ut = un;
            } while (ut > ROOTVSMALL && err > 0.01 && ++it < 10);
            uTau = fmax(0.0, ut);
        }
        nb[j] = fmax(0.0, uTau * uTau / (magGradU + ROOTVSMALL) - nu);
    });
}

// ===================================================================== k-omega SST
void Simple::turbulence()
{
    StageClock clock(timing, stageTime);
    stage("T.start");
    computeDivU();
    stage("T.divU");
    computeStrainAndProduction();
    stage("T.G_pre");
    clock.lap("T.grad");
    omegaWallFunction();
    stage("T.G");
    computeBlendingFunctions();
    stage("T.F1");
    clock.lap("T.prep");
    omegaEquation();
    clock.lap("T.omega");
    kEquation();
    clock.lap("T.k");
    // correctNut(S2) with the S2 from the start of correct(); F23 is re-evaluated with the new k, omega
    correctNut(S2, S2b);
    stage("T.nut");
    if (cfg.transition) gammaEquation();
    clock.lap("T.gamma");
}

// divU = fvc::div(fvc::absolute(phi, U)): absolute() only adds mesh motion, not MRF
void Simple::computeDivU()
{
    if (cfg.moving) {
        double* a = fTmp; const double *ph = phi, *mf = meshPhi;
        forEach(m.nF, [=] __device__(long f) { a[f] = ph[f] + mf[f]; });
        surfaceIntegrate(a, divU);
    } else surfaceIntegrate(phi, divU);
}

// grad(U), S2, GbyNu0, G = nut*GbyNu0
void Simple::computeStrainAndProduction()
{
    const int nC = m.nC, nB = m.nB;
    gradField(U, tGradU, tGradUb);
    const double *g = tGradU, *gb = tGradUb, *ni = nut.in; double *s2 = S2, *s2b = S2b, *gn = GbyNu0, *Gp = G;
    forEach(nC, [=] __device__(long c) {
        double t[9]; loadTensor(g, nC, c, t);
        s2[c] = 2 * magSqrSymm(t);
        const double tr = t[0] + t[4] + t[8];
        double sum = 0.0;  // gradU && devTwoSymm(gradU)
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
            const double dts = (t[3 * i + j] + t[3 * j + i]) - (i == j ? (2.0 / 3.0) * tr : 0.0);
            sum += t[3 * i + j] * dts;
        }
        gn[c] = sum; Gp[c] = ni[c] * sum;
    });
    forEach(nB, [=] __device__(long j) { s2b[j] = strainS2(gb, nB, j); });
}

// omega.boundaryFieldRef().updateCoeffs(): omegaWallFunction (G and omega in wall cells), inletOutlet valueFraction
void Simple::omegaWallFunction()
{
    DM mm = m; const int nC = m.nC, nB = m.nB;
    const double nu = cfg.nu;
    updateMixedVF(omega);
    const double Cmu25 = std::sqrt(std::sqrt(cfg.Cmu)), kap = cfg.kappa, b1w = cfg.wfBeta1, nB_ = cfg.blendN;
    double *G0 = wk1, *om0 = wk2;
    CK(cudaMemsetAsync(G0, 0, sizeof(double) * nC, curStream())); CK(cudaMemsetAsync(om0, 0, sizeof(double) * nC, curStream()));
    const double *ki = k.in, *nb = nut.b, *ui = U.in, *ub = U.b; const int8_t* okd = omega.kind;
    const bool blended = cfg.omegaBlended; const double *Gc = G, Cmu5 = std::sqrt(cfg.Cmu), Ew = cfg.E;
    // per wall cell accumulation in face order (cells with several wall faces: sum in face order)
    forEach(nC, [=] __device__(long c) {
        double g0 = 0.0, o0 = 0.0; bool any = false;
        forBoundaryFaces(mm, c, [&](int f, int j) {
            if (okd[j] != BC_OMEGAWF) return;
            any = true;
            const double y = mm.nwy[j], kc = ki[c], cw = mm.cornerW[j];
            const double omegaVis = 6.0 * nu / (b1w * (y * y));
            const double omegaLog = sqrt(kc) / (Cmu25 * kap * y);
            double ob;
            if (nB_ == 2.0) ob = sqrt(omegaVis * omegaVis + omegaLog * omegaLog);
            else ob = pow(pow(omegaVis, nB_) + pow(omegaLog, nB_), 1.0 / nB_);
            const double dcf = mm.dc[f];
            const double s0 = dcf * (ub[j] - ui[c]), s1 = dcf * (ub[nB + j] - ui[nC + c]), s2 = dcf * (ub[2 * nB + j] - ui[2 * nC + c]);
            const double magGradUw = sqrt(s0 * s0 + s1 * s1 + s2 * s2);
            if (!blended) { o0 += cw * ob; g0 += cw * (nb[j] + nu) * magGradUw * Cmu25 * sqrt(kc) / (kap * y); return; }
            const double Rey = y * sqrt(kc) / nu, yPlus = Cmu25 * Rey, uPlus = (1 / kap) * log(Ew * yPlus);
            const double lamFrac = exp(-Rey / 11), turbFrac = 1 - lamFrac;
            const double uStar = sqrt(lamFrac * nu * magGradUw + turbFrac * Cmu5 * kc);
            const double t = uStar * magGradUw * y / uPlus;
            o0 += cw * (lamFrac * omegaVis + turbFrac * (uStar / (Cmu5 * kap * y)));
            g0 += cw * (lamFrac * Gc[c] + turbFrac * (t * t) / (nu * kap * yPlus));
        });
        if (any) { G0[c] = g0; om0[c] = o0; }
    });
    double *Gp = G, *oi = omega.in, *ob = omega.b;
    forEach(nC, [=] __device__(long c) { if (hasOmegaWallFace(mm, okd, c)) { Gp[c] = G0[c]; oi[c] = om0[c]; } });
    forEach(nB, [=] __device__(long j) { if (okd[j] == BC_OMEGAWF) ob[j] = om0[mm.own[mm.nI + j]]; });
}

// CDkOmega = 2*alphaOmega2*(grad(k) & grad(omega))/omega ; F1 ; F23
void Simple::computeBlendingFunctions()
{
    const int nC = m.nC, nB = m.nB;
    const SST s = sst();
    double *gk = wk3, *gkb = fTmp3, *go = wk4, *gob = sTmp;
    gradField(k, gk, gkb); gradField(omega, go, gob);
    const double *ki = k.in, *kb = k.b, *oi = omega.in, *ob = omega.b, *yi = yF.in, *ybb = yF.b;
    double *cd = CDk, *cdb = CDkb, *f1 = F1, *f1b = F1b, *f23 = F23, *f23b = F23b;
    forEach(nC, [=] __device__(long c) {
        cd[c] = (2 * s.alphaOmega2) * dot3(gk, go, nC, c) / oi[c];
        f1[c] = s.F1(ki[c], oi[c], yi[c], cd[c]);
        f23[c] = s.F2(ki[c], oi[c], yi[c]);
    });
    forEach(nB, [=] __device__(long j) {
        cdb[j] = (2 * s.alphaOmega2) * dot3(gkb, gob, nB, j) / ob[j];
        f1b[j] = s.F1(kb[j], ob[j], ybb[j], cdb[j]);
        f23b[j] = s.F2(kb[j], ob[j], ybb[j]);
    });
}

// convection of a turbulence scalar (upwind, optionally the linearUpwind correction and the bounded term);
// leaves grad(F) in wk3 for the laplacian
void Simple::upwindTransport(Matrix& M, Field& F, bool linearUpwind, bool bounded)
{
    double* wts = wk1; const double* ph = phi;
    forEach(m.nI, [=] __device__(long f) { wts[f] = ph[f] >= 0 ? 1.0 : 0.0; });
    convectionUpwind(M, F, wts);
    gradField(F, wk3, fTmp3);
    if (linearUpwind) linearUpwindCorrection(M, wk3);
    if (bounded) boundedSp(M);
}

// sTmp = magSf*D, D = alpha(F1)*nut + nu with alpha blended between the k-omega and k-epsilon values
void Simple::sstDiffusivity(double alpha1, double alpha2)
{
    DM mm = m; const double nu = cfg.nu;
    double* gMSf = sTmp; const double *f1 = F1, *f1b = F1b, *ni = nut.in, *nb = nut.b;
    forEach(m.nF, [=] __device__(long f) {
        auto D = [&](double F, double nt) { return (F * (alpha1 - alpha2) + alpha2) * nt + nu; };
        gMSf[f] = faceValue(mm, f, [&](int c) { return D(f1[c], ni[c]); }, [&](long j) { return D(f1b[j], nb[j]); }) * mm.magSf[f];
    });
}

void Simple::omegaEquation()
{
    DM mm = m; const int nC = m.nC;
    const SST s = sst();
    // GbyNu = min(GbyNu0, (c1/a1)*betaStar*omega*max(a1*omega, b1*F23*sqrt(S2)))
    // (DES: omega production is not limited, kOmegaSSTDES::GbyNu)
    double* gn = GbyNu0; const double *oi = omega.in, *f23 = F23, *s2 = S2;
    if (!cfg.iddes) forEach(nC, [=] __device__(long c) { gn[c] = fmin(gn[c], ((s.c1 / s.a1) * s.betaStar) * oi[c] * fmax(s.a1 * oi[c], s.b1 * f23[c] * sqrt(s2[c]))); });
    stage("T.GbyNu");
    Matrix& M = Momega; M.zero();
    upwindTransport(M, omega, cfg.omegaLinearUpwind, cfg.boundedOmega);
    // - laplacian(DomegaEff(F1), omega), DomegaEff = alphaOmega(F1)*nut + nu
    sstDiffusivity(cfg.alphaOmega1, cfg.alphaOmega2);
    laplacian(M, 0, omega, sTmp, -1.0, false, wk3);
    // sources
    double *dg = M.diag, *src = M.source; const double *dv = divU, *cdk = CDk, *f1 = F1; const double omInf = cfg.omegaInf;
    forEach(nC, [=] __device__(long c) {
        const double V = mm.V[c], F = f1[c];
        const double gam = F * (s.gamma1 - s.gamma2) + s.gamma2, bet = F * (s.beta1 - s.beta2) + s.beta2;
        const double om = oi[c];
        const double x = (2.0 / 3.0) * gam * dv[c];
        const double z = (F - 1.0) * cdk[c] / om;
        dg[c] += V * fmax(x, 0.0) + V * (bet * om) + V * fmax(z, 0.0);
        src[c] += V * (gam * gn[c]) - V * fmin(x, 0.0) * om - V * fmin(z, 0.0) * om + V * (bet * (omInf * omInf));
    });
    if (cfg.transient) ddt(M, 1, om0, om00, om000);
    stage("T.omegaEqn_raw");
    relax(M, omega, forThisCorrector(cfg.relaxOmega, cfg.relaxOmegaFinal));
    constrainOmegaWallCells(M);
    stage("T.omegaEqn");
    solveMatrix(M, omega, 0, forThisCorrector(cfg.solOmega, cfg.solOmegaFinal), false, "omega");
    evaluateBCs(omega);
    stage("T.omega_solved");
    bound(omega, cfg.omegaMin);
    stage("T.omega");
}

// boundaryManipulate: setValues(wall cells, omega internal)
void Simple::constrainOmegaWallCells(Matrix& M)
{
    DM mm = m; const int nC = m.nC, nB = m.nB, nI = m.nI;
    double *up = M.upper, *lo = M.lower, *ic = M.ic, *bc = M.bc, *dg = M.diag, *src = M.source;
    const double* oi = omega.in; const int8_t* okd = omega.kind; double* cons = wk2;
    forEach(nC, [=] __device__(long c) { cons[c] = hasOmegaWallFace(mm, okd, c) ? 1.0 : 0.0; });
    forEach(nC, [=] __device__(long c) {
        double s = 0.0;
        forInternalFaces(mm, c, [&](int f, bool owner) {
            const int o = owner ? mm.nei[f] : mm.own[f];
            if (cons[o] != 0.0) s += (owner ? up[f] : lo[f]) * oi[o];
        });
        src[c] -= s;
    });
    forEach(nI, [=] __device__(long f) { if (cons[mm.own[f]] != 0.0 || cons[mm.nei[f]] != 0.0) { up[f] = 0.0; lo[f] = 0.0; } });
    forEach(nB, [=] __device__(long j) { if (cons[mm.own[mm.nI + j]] != 0.0) { ic[j] = 0.0; bc[j] = 0.0; } });
    forEach(nC, [=] __device__(long c) { if (cons[c] != 0.0) src[c] = oi[c] * dg[c]; });
}

void Simple::kLowReWallFunction()
{
    DM mm = m; const int nB = m.nB;
    const double nu = cfg.nu;
    const double Cmu25 = std::sqrt(std::sqrt(cfg.Cmu)), kap = cfg.kappa;
    double ypl = 11; for (int i = 0; i < 10; ++i) ypl = std::log(std::max(cfg.E * ypl, 1.0)) / kap;
    const double yPlusLam = ypl, Ceps2 = cfg.kCeps2, Ck_ = cfg.kCk, Bk = cfg.kBk, C = cfg.kC;
    double* kb = k.b; const double* ki = k.in; const int8_t* kk = k.kind;
    forEach(nB, [=] __device__(long j) {
        if (kk[j] != BC_KLOWRE) return;
        const double uTau = Cmu25 * sqrt(ki[mm.own[mm.nI + j]]);
        const double yPlus = uTau * mm.nwy[j] / nu;
        double kw;
        if (yPlus > yPlusLam) kw = Ck_ / kap * log(yPlus) + Bk;
        else { const double Cf = 1.0 / ((yPlus + C) * (yPlus + C)) + 2.0 * yPlus / (C * C * C) - 1.0 / (C * C); kw = 2400.0 / (Ceps2 * Ceps2) * Cf; }
        kw *= uTau * uTau;
        kb[j] = fmax(kw, SMALL);
    });
}

// k dissipation rate per unit k: betaStar*omega (RAS), sqrt(k)/lTilde (IDDES)
void Simple::computeDissipation(double* dis)
{
    const int nC = m.nC;
    const SST s = sst();
    const double *oi = omega.in;
    if (!cfg.iddes) {
        forEach(nC, [=] __device__(long c) { dis[c] = s.betaStar * oi[c]; });
        return;
    }
    const double nu = cfg.nu;
    const CaseConfig c_ = cfg;
    const double *g = tGradU, *hm_ = hmax, *dl = delta, *yi = yF.in, *ni = nut.in, *ki = k.in, *f1 = F1; double* fdt_ = fdTilda;
    forEach(nC, [=] __device__(long c) {
        double mg2 = 0.0; for (int q = 0; q < 9; ++q) mg2 += g[size_t(q) * nC + c] * g[size_t(q) * nC + c];
        const double y = yi[c], ky = c_.kappaDES * y;
        const double den = fmax(sqrt(mg2), SMALL) * (ky * ky);
        const double rdt = fmin(ni[c] / den, 10.0), rdl = fmin(nu / den, 10.0);
        const double al = fmax(0.25 - y / hm_[c], -5.0), al2 = al * al;
        const double fB = fmin(2.0 * exp(-9.0 * al2), 1.0);
        const double fdt = 1.0 - tanh(pow(c_.Cdt1 * rdt, c_.Cdt2));
        const double fd = fmax(1.0 - fdt, fB);
        const double lRAS = sqrt(ki[c]) / (s.betaStar * oi[c]);
        const double CDES = f1[c] * (c_.CDESkom - c_.CDESkeps) + c_.CDESkeps;
        const double lLES = CDES * dl[c];
        double l;
        if (c_.fe) {
            const double fe1 = 2.0 * exp((al >= 0 ? -11.09 : -9.0) * al2);
            const double ct = c_.Ct * c_.Ct * rdt, cl = c_.Cl * c_.Cl * rdl;
            const double fe2 = 1.0 - fmax(tanh(ct * ct * ct), tanh(pow(cl, 10.0)));
            const double fe = fmax(fe1 - 1.0, 0.0) * fe2;
            l = fd * (1.0 + fe) * lRAS + (1.0 - fd) * lLES;
        } else l = fd * lRAS + (1.0 - fd) * lLES;
        fdt_[c] = fd;
        dis[c] = sqrt(ki[c]) / fmax(l, SMALL);
    });
}

void Simple::kEquation()
{
    DM mm = m; const int nC = m.nC;
    const SST s = sst();
    // kLowReWallFunction::updateCoeffs + inletOutlet valueFraction (fvMatrix construction)
    updateMixedVF(k);
    kLowReWallFunction();
    Matrix& M = Mk; M.zero();
    upwindTransport(M, k, cfg.kLinearUpwind, cfg.boundedK);
    sstDiffusivity(cfg.alphaK1, cfg.alphaK2);
    laplacian(M, 0, k, sTmp, -1.0, false, wk3);
    double* dis = wk1;
    computeDissipation(dis);
    double *dg = M.diag, *src = M.source; const double *dv = divU, *Gp = G, *ki = k.in, *oi = omega.in, *gi = gam.in, *pk = Pklim;
    const double bOK = cfg.betaStar * cfg.omegaInf * cfg.kInf;
    forEach(nC, [=] __device__(long c) {
        const double V = mm.V[c];
        const double Pk = gi[c] * fmin(Gp[c], ((s.c1 * s.betaStar) * ki[c]) * oi[c]);
        const double x = (2.0 / 3.0) * dv[c];
        const double eps = fmax(gi[c], 0.1) * dis[c];
        dg[c] += V * fmax(x, 0.0) + V * eps;
        src[c] += V * Pk - V * fmin(x, 0.0) * ki[c] + V * bOK + V * pk[c];
    });
    if (cfg.transient) ddt(M, 1, k0, k00, k000);
    stage("T.kEqn_raw");
    relax(M, k, forThisCorrector(cfg.relaxK, cfg.relaxKFinal));
    stage("T.kEqn");
    solveMatrix(M, k, 0, forThisCorrector(cfg.solK, cfg.solKFinal), false, "k");
    evaluateBCs(k);
    stage("T.k_solved");
    bound(k, cfg.kMin);
    stage("T.k");
}

// ===================================================================== gamma transition
void Simple::gammaEquation()
{
    computeTransitionFlowFeatures();
    computeTransitionOnset();
    solveGammaEquation();
    computePkLimiter();
    stage("G.Pklim");
}

// vorticity and strain rate of the velocity in the rotating frame, and the wall-normal gradient dVdy
void Simple::computeTransitionFlowFeatures()
{
    DM mm = m; const int nC = m.nC, nB = m.nB;
    const V3 rotation = cfg.Omega, origin = cfg.origin;
    // Urel (calculated patches): zone cells U - Omega ^ (C - origin), included boundary faces 0
    if (urel.in.n == 0) { urel.alloc(3, nC, nB); un.alloc(1, nC, nB); std::vector<int8_t> kd(nB, BC_CALC); urel.kind.upload(kd); un.kind.upload(kd); }
    {
        double *ri = urel.in, *rb = urel.b; const double *ui = U.in, *ub = U.b;
        forEach(nC, [=] __device__(long c) {
            V3 u = at(ui, nC, c);
            if (mm.zone[c]) u = sub(u, cross(rotation, sub(mm.cellCentre(c), origin)));
            for (int q = 0; q < 3; ++q) ri[q * nC + c] = u[q];
        });
        forEach(nB, [=] __device__(long j) { const bool inc = mm.mrfFace[mm.nI + j] == 1; for (int q = 0; q < 3; ++q) rb[q * nB + j] = inc ? 0.0 : ub[q * nB + j]; });
    }
    stage("G.Urel");
    // grad(Urel) Gauss linear -> Omega, S
    urel.gs = un.gs = cfg.gradDefault;
    gradField(urel, wk1, fTmp3);
    {
        const double* g = wk1; double *vo = gVort, *sv = gS;
        forEach(nC, [=] __device__(long c) {
            double t[9]; loadTensor(g, nC, c, t);
            vo[c] = sqrt(2 * magSqrSkew(t)); sv[c] = sqrt(2 * magSqrSymm(t));
        });
    }
    // n = grad(y)/max(|grad(y)|, SMALL); Un = n & Urel; dVdy = n & grad(Un)
    double *gy = wk2, *gyb = fTmp;  // 3*nC, 3*nB
    gradField(yF, gy, gyb);
    forEach(nC, [=] __device__(long c) { normalise3(gy, nC, c); });
    forEach(nB, [=] __device__(long j) { normalise3(gyb, nB, j); });
    stage("G.n");
    double *ui = un.in, *ubb = un.b; const double *ri = urel.in, *rb = urel.b;
    forEach(nC, [=] __device__(long c) { ui[c] = dot3(gy, ri, nC, c); });
    forEach(nB, [=] __device__(long j) { ubb[j] = dot3(gyb, rb, nB, j); });
    double *gu = wk3, *gub = sTmp;
    gradField(un, gu, gub);
    double* dv = gdVdy;
    forEach(nC, [=] __device__(long c) { dv[c] = dot3(gy, gu, nC, c); });
    stage("G.dVdy");
}

// onset functions -> Pc (wk3), Ec (wk4), Rev (wk2)
void Simple::computeTransitionOnset()
{
    const int nC = m.nC;
    const double nu = cfg.nu;
    const CaseConfig c = cfg;
    const double *ki = k.in, *oi = omega.in, *yi = yF.in, *S = gS, *Om = gVort, *dv = gdVdy;
    double *Pc = wk3, *Ec = wk4, *Rv = wk2;
    forEach(nC, [=] __device__(long cc) {
        const double y = yi[cc];
        const double lambda = fmax(fmin(-7.57e-3 * dv[cc] * (y * y) / nu + 0.0128, 1.0), -1.0);
        const double TuL = fmin(100 * sqrt(2.0 / 3.0 * ki[cc]) / (oi[cc] * y), 100.0);
        double f;
        if (lambda >= 0) f = fmin(1 + c.CPG1 * lambda, c.CPG1lim);
        else f = fmin(1 + c.CPG2 * lambda + c.CPG3 * fmin(lambda + 0.0681, 0.0), c.CPG2lim);
        const double FPG = fmax(f, 0.0);
        const double ReThetac = c.CTU1 + c.CTU2 * exp(-c.CTU3 * TuL * FPG);
        const double Rev = (y * y) * S[cc] / nu;
        const double RT = ki[cc] / (nu * oi[cc]);
        const double Fonset1 = Rev / (2.2 * ReThetac);
        const double Fonset2 = fmin(Fonset1, 2.0);
        const double r3 = RT / 3.5, Fonset3 = fmax(1 - r3 * r3 * r3, 0.0);
        const double Fonset = fmax(Fonset2 - Fonset3, 0.0);
        const double r2 = RT / 2.0, r4 = (r2 * r2) * (r2 * r2);
        const double Fturb = exp(-r4);
        Pc[cc] = c.Flength * S[cc] * Fonset;
        Ec[cc] = c.ca2 * Om[cc] * Fturb;
        Rv[cc] = Rev;
    });
}

// gammaInt equation
void Simple::solveGammaEquation()
{
    DM mm = m; const int nC = m.nC, nI = m.nI, nF = m.nF;
    const double nu = cfg.nu;
    updateMixedVF(gam);
    Matrix& M = Mgam; M.zero();
    // limitedLinear 1 weights from grad(gammaInt) (Gauss linear)
    double *gg = wk1, *ggb = fTmp3;
    gradField(gam, gg, ggb);
    double* wts = sTmp + nF; const double *ph = phi, *gi = gam.in;
    forEach(nI, [=] __device__(long f) {
        const int P = mm.own[f], N = mm.nei[f];
        const double gradf = gi[N] - gi[P];
        const double d0 = mm.ccN(0, f) - mm.cc(0, P), d1 = mm.ccN(1, f) - mm.cc(1, P), d2 = mm.ccN(2, f) - mm.cc(2, P);
        const int cu = ph[f] > 0 ? P : N;
        const bool nb = cu == N;   // the neighbour's gradient turned into the owner frame
        const double gradcf = d0 * (nb ? mm.sg(0, f) : 1.0) * gg[cu] + d1 * (nb ? mm.sg(1, f) : 1.0) * gg[nC + cu] + d2 * (nb ? mm.sg(2, f) : 1.0) * gg[2 * nC + cu];
        double r;
        if (fabs(gradcf) >= 1000 * fabs(gradf)) r = 2 * 1000 * (gradcf >= 0 ? 1.0 : -1.0) * (gradf >= 0 ? 1.0 : -1.0) - 1;
        else r = 2 * (gradcf / gradf) - 1;
        const double lim = fmin(fmax(2.0 * r, 0.0), 1.0);
        wts[f] = lim * mm.w[f] + (1.0 - lim) * (ph[f] >= 0 ? 1.0 : 0.0);
    });
    convectionUpwind(M, gam, wts);
    if (cfg.boundedGamma) boundedSp(M);
    double* gMSf = sTmp; const double *ni = nut.in, *nb = nut.b; const double sg = cfg.sigmaGamma;
    forEach(nF, [=] __device__(long f) {
        gMSf[f] = faceValue(mm, f, [&](int c) { return nu + ni[c] / sg; }, [&](long j) { return nu + nb[j] / sg; }) * mm.magSf[f];
    });
    laplacian(M, 0, gam, gMSf, -1.0, false, gg);
    double *dg = M.diag, *src = M.source; const double *Pc = wk3, *Ec = wk4; const double ce2 = cfg.ce2;
    forEach(nC, [=] __device__(long c) {
        const double V = mm.V[c], g0 = gi[c];
        src[c] += V * (Pc[c] * g0) + V * (Ec[c] * g0);
        dg[c] += V * (Pc[c] * g0) + V * (ce2 * Ec[c] * g0);
    });
    if (cfg.transient) ddt(M, 1, ga0, ga00, ga000);
    stage("G.gammaEqn_raw");
    relax(M, gam, forThisCorrector(cfg.relaxGamma, cfg.relaxGammaFinal));
    stage("G.gammaEqn");
    solveMatrix(M, gam, 0, forThisCorrector(cfg.solGamma, cfg.solGammaFinal), false, "gammaInt");
    evaluateBCs(gam);
    stage("G.gamma_solved");
    bound(gam, 0.0);
    double* gi2 = gam.in;
    forEach(nC, [=] __device__(long c) { gi2[c] = fmin(gi2[c], 1.0); });
    evaluateBCs(gam);
    stage("G.gammaInt");
}

void Simple::computePkLimiter()
{
    const int nC = m.nC;
    const double nu = cfg.nu;
    const CaseConfig c = cfg;
    const double *gi = gam.in, *ni = nut.in, *S = gS, *Om = gVort, *Rv = wk2; double* pk = Pklim;
    forEach(nC, [=] __device__(long cc) {
        const double FonLim = fmin(fmax(Rv[cc] / (2.2 * c.ReThetacLim) - 1, 0.0), 3.0);
        pk[cc] = 5 * c.Ck * fmax(gi[cc] - 0.2, 0.0) * (1 - gi[cc]) * FonLim * fmax(3 * c.CSEP * nu - ni[cc], 0.0) * S[cc] * Om[cc];
    });
}

} // namespace gf
