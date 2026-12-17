// salsa.cu: SpalartAllmarasSALSA, the strain-adaptive linear Spalart-Allmaras model (Rung, Bunge, Schatz, Thiele, AIAA J. 41(7), 2003)
// in the formulation of github.com/JanisGeise/OF_SA_SALSA (SpalartAllmarasSALSABase::correct(), RANS: dTilda = wall distance).
//
//   ddt(nuTilda) + div(phi, nuTilda) - laplacian((nuTilda + nu)/sigma, nuTilda) - Cb2/sigma |grad nuTilda|^2
//       == Cb1Eff Shat nuTilda (1 - ft2) - (Cw1Eff fw - Cb1Eff/kappa^2 ft2) nuTilda^2/y^2
//
//   nut = nuTilda fv1,  chi = nuTilda/nu,  fv1 = chi^3/(chi^3 + Cv1^3),  fv2 = 1 - chi/(1 + chi fv1)
//   S*  = sqrt(2) |dev(symm(grad U))|,  Omega = sqrt(2) |skew(grad U)|
//   useSmod:  Shat = S* (1/chi + fv1), strain measure S = S*;  else Shat = S = Stilda = max(Omega + fv2 nuTilda/(kappa y)^2, Cs Omega)
//   gamma  = max((1.01 r)^0.65, max(0, 1 - tanh(chi/68))^0.65),  r = min(nuTilda/(max(S, SMALL) (kappa y)^2), 10)
//   Cb1Eff = Cb1 sqrt(min(1.25, max(gamma, 0.75))),  Cw1Eff = Cb1Eff/kappa^2 + (1 + Cb2)/sigma
//   fw     = g ((1 + Cw3^6)/(g^6 + Cw3^6))^(1/6),  g = r + Cw2 (r^6 - r)
//   useRmod:  r of fw = min(1.6 tanh(0.7 Psi/Shat_r), 10),  Psi = sqrt(rhoInf/rho) nuTilda/(kappa y)^2,
//             Shat_r = S_r (1/chi + fv1), S_r = S* (useSmod) or Omega;  else r as above
// Not a transition model: gamma is an algebraic factor on the production, not an intermittency.
#include "simple.cuh"

#include <cmath>

namespace gf {

namespace {

struct SalsaCoeffs {
    double sigma, kappa, Cb1, Cb2, Cw2, Cw3, Cv1, Cs, Ct3, Ct4, rhoInf, nu;
    bool ft2, sMod, rMod, useGamma;

    __device__ double fv1(double chi) const { const double c3 = chi * chi * chi; return c3 / (c3 + Cv1 * Cv1 * Cv1); }

    // production coefficient P (source = P nuTilda) and destruction coefficient D (diagonal = D nuTilda/y^2) of a cell
    __device__ void terms(double nuT, const double* t, double y, double& P, double& D) const
    {
        const double chi = nuT / nu, f1 = fv1(chi);
        // magSqr(symm(g)), magSqr(skew(g)), trace of the velocity gradient g[9]
        double sym = 0.0, skw = 0.0;
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
            const double s = 0.5 * (t[3 * i + j] + t[3 * j + i]), a = 0.5 * (t[3 * i + j] - t[3 * j + i]);
            sym += s * s; skw += a * a;
        }
        const double tr = t[0] + t[4] + t[8];
        const double Omega = sqrt(2.0 * skw), Sstar = sqrt(2.0 * fmax(sym - tr * tr / 3.0, 0.0));
        const double kd2 = (kappa * y) * (kappa * y);
        const double eps = SMALL;
        double S = Sstar;
        if (!sMod) {
            const double f2 = 1.0 - chi / (1.0 + chi * f1);
            S = fmax(Omega + f2 * nuT / kd2, Cs * Omega);
        }
        // Gamma_eff
        const double r = fmin(nuT / (fmax(S, eps) * kd2), 10.0);
        const double a1 = pow(1.01 * r, 0.65), a2 = pow(fmax(0.0, 1.0 - tanh(chi / 68.0)), 0.65);
        const double gam = useGamma ? sqrt(fmin(1.25, fmax(fmax(a1, a2), 0.75))) : 1.0;
        const double Cb1Eff = Cb1 * gam, Cw1Eff = Cb1Eff / (kappa * kappa) + (1.0 + Cb2) / sigma;
        const double Shat = sMod ? S * (1.0 / fmax(chi, eps) + f1) : S;
        double rw = r;
        if (rMod) {
            const double Sr = sMod ? Sstar : Omega;
            const double Psi = sqrt(rhoInf) * nuT / kd2;   // incompressible: rho = 1
            rw = fmin(1.6 * tanh(0.7 * Psi / fmax(Sr * (1.0 / fmax(chi, eps) + f1), eps)), 10.0);
        }
        const double g = rw + Cw2 * (pow(rw, 6.0) - rw);
        const double Cw36 = pow(Cw3, 6.0);
        const double fw = g * pow((1.0 + Cw36) / (pow(g, 6.0) + Cw36), 1.0 / 6.0);
        const double ft2v = ft2 ? Ct3 * exp(-Ct4 * chi * chi) : 0.0;
        P = Cb1Eff * Shat * (1.0 - ft2v);
        D = Cw1Eff * fw - Cb1Eff / (kappa * kappa) * ft2v;
    }
};

SalsaCoeffs salsaCoeffs(const CaseConfig& c)
{
    return SalsaCoeffs{c.saSigma, c.saKappa, c.saCb1, c.saCb2, c.saCw2, c.saCw3, c.saCv1, c.saCs, c.saCt3, c.saCt4, c.saRhoInf, c.nu, c.saFt2, c.useSmod, c.useRmod, c.useGamma};
}

} // namespace

// nut = nuTilda fv1, then the wall treatment of nut (nutLowRe: 0, nutUSpalding: the wall function, else nuTilda fv1 of the boundary value)
void Simple::correctNutSalsa()
{
    const int nC = m.nC, nB = m.nB;
    const SalsaCoeffs s = salsaCoeffs(cfg);
    const double *ti = nuTilda.in, *tb = nuTilda.b; double *ni = nut.in, *nb = nut.b; const int8_t* nk = nut.kind;
    forEach(nC, [=] __device__(long c) { ni[c] = ti[c] * s.fv1(ti[c] / s.nu); });
    forEach(nB, [=] __device__(long j) {
        if (nk[j] == BC_NUTSPALDING) return;   // the wall function starts from its own value
        nb[j] = nk[j] == BC_NUTLOWRE ? 0.0 : tb[j] * s.fv1(tb[j] / s.nu);
    });
    correctNutWall();
}

void Simple::salsaTurbulence()
{
    DM mm = m; const int nC = m.nC;
    const SalsaCoeffs s = salsaCoeffs(cfg);
    gradField(U, tGradU, tGradUb);
    stage("T.grad");
    updateMixedVF(nuTilda);
    Matrix& M = Mnu; M.zero();
    upwindTransport(M, nuTilda, cfg.nuTildaLinearUpwind, cfg.boundedNuTilda);   // leaves grad(nuTilda) in wk3
    // - laplacian((nuTilda + nu)/sigma, nuTilda)
    {
        double* gMSf = sTmp; const double *ti = nuTilda.in, *tb = nuTilda.b; const double nu = cfg.nu, sg = cfg.saSigma;
        forEach(m.nF, [=] __device__(long f) {
            gMSf[f] = faceValue(mm, f, [&](int c) { return (ti[c] + nu) / sg; }, [&](long j) { return (tb[j] + nu) / sg; }) * mm.magSf[f];
        });
    }
    laplacian(M, 0, nuTilda, sTmp, -1.0, false, wk3);
    // sources: Cb2/sigma |grad nuTilda|^2 (explicit), production, implicit destruction
    {
        double *dg = M.diag, *src = M.source; const double *ti = nuTilda.in, *yi = yF.in, *g = tGradU, *gn = wk3;
        const double cb2s = cfg.saCb2 / cfg.saSigma;
        forEach(nC, [=] __device__(long c) {
            double t[9]; loadTensor(g, nC, c, t);
            double P, D; s.terms(ti[c], t, yi[c], P, D);
            const double V = mm.V[c], y = yi[c], nt = ti[c];
            const double gx = gn[c], gy = gn[nC + c], gz = gn[2 * nC + c];
            src[c] += V * (cb2s * (gx * gx + gy * gy + gz * gz) + P * nt);
            dg[c] += V * (D * nt / (y * y));
        });
    }
    if (cfg.transient) ddt(M, 1, nt0, nt00, nt000);
    stage("T.nuTildaEqn_raw");
    relax(M, nuTilda, forThisCorrector(cfg.relaxNuTilda, cfg.relaxNuTildaFinal));
    stage("T.nuTildaEqn");
    solveMatrix(M, nuTilda, 0, forThisCorrector(cfg.solNuTilda, cfg.solNuTildaFinal), false, "nuTilda");
    evaluateBCs(nuTilda);
    stage("T.nuTilda_solved");
    bound(nuTilda, cfg.nuTildaMin);
    correctNutSalsa();
    stage("T.nut");
}

} // namespace gf
