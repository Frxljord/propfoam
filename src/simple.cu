// simple.cu: GPU twin of simpleFoam (v2512) + MRF + kOmegaSSTGamma (and its IDDES variant). See simple.cuh; the rest of Simple is in momentum.cu, turbulence.cu and simple_io.cu.
// Sequence and expression forms follow simpleFoam.C/UEqn.H/pEqn.H, kOmegaSSTBase::correct(),
// kOmegaSSTGamma::correctGammaInt() and the boundary-condition update/evaluate state machine.
// This file: construction, the shared finite-volume operators and the iteration driver.
// momentum.cu: UEqn / pEqn; turbulence.cu: turbulence and transition; simple_io.cu: case fields and forces.
#include "simple.cuh"
#include "fvops.cuh"

#include <algorithm>
#include <cmath>

namespace gf {

// ===================================================================== kernels / helpers
void Simple::surfaceIntegrate(const double* ssf, double* out) { gf::surfaceIntegrate(m, ssf, out); }

void Simple::buildLeastSquares() { leastSquaresVectors(m, lsInv, lsP, lsN); }

void Simple::gradScalar(const FV& F, int c, GradSpec gs, double* gi, double* gb, int col, int ldc)
{
    gradComponent(m, F, c, gs, lsP, lsN, gi, gb, col, ldc);
}

void Simple::gradField(Field& F, double* gi, double* gb)
{
    FV v = view(F, m);
    if (F.nComp == 1) gradScalar(v, 0, F.gs, gi, gb, 0, 1);
    else for (int c = 0; c < 3; ++c) gradScalar(v, c, F.gs, gi, gb, c, 3);
}

// mixed-type valueFraction update (inletOutlet: neg(phi); pressureInletOutletVelocity: neg(phi) flag)
void Simple::updateMixedVF(Field& F)
{
    DM mm = m; const double* ph = phi; double* vf = F.vf; const int8_t* kd = F.kind;
    forEach(m.nB, [=] __device__(long j) {
        if (kd[j] == BC_INLETOUTLET || kd[j] == BC_PIOV) vf[j] = ph[mm.nI + j] < 0 ? 1.0 : 0.0;
    });
}

// evaluate(): boundary values from internal values (fixed-like and calculated patches unchanged)
void Simple::evaluateBCs(Field& F)
{
    DM mm = m; FV v = view(F, m);
    forEach(m.nB, [=] __device__(long j) {
        const int8_t k = v.kind[j]; const int P = mm.own[mm.nI + j];
        if (k == BC_ZEROGRAD) { for (int c = 0; c < v.nComp; ++c) v.b[c * v.nB + j] = v.I(c, P); }
        else if (k == BC_SLIPMOVE) { for (int c = 0; c < 3; ++c) v.b[c * v.nB + j] = slipValue(mm, v, c, int(j)); }
        else if (k == BC_INLETOUTLET) { const double t = v.vf[j]; for (int c = 0; c < v.nComp; ++c) v.b[c * v.nB + j] = (1 - t) * (v.I(c, P) + 0.0) + t * v.ref[c * v.nB + j]; }
        else if (k == BC_PIOV) piovEvaluate(mm, v, j);
    });
}

// MRFZone::correctBoundaryVelocity: included (non-coupled) boundary faces of zone cells get Omega ^ (Cf - origin)
void Simple::mrfCorrectBoundaryVelocity()
{
    DM mm = m; double* ub = U.b; const V3 omega = cfg.Omega, origin = cfg.origin; const int nB = m.nB;
    forEach(nB, [=] __device__(long j) {
        const int f = mm.nI + int(j);
        if (mm.mrfFace[f] != 1) return;
        put(ub, nB, j, cross(omega, sub(mm.faceCentre(f), origin)));
    });
}

void Simple::laplacian(Matrix& M, int comp0, Field& F, const double* gMSf, double sign, bool storeFFC, const double* gradIn)
{
    fvmLaplacian(m, M, comp0, F, gMSf, sign, storeFFC, gradIn, cfg.snGradLimit, fTmp);
}

// gaussConvectionScheme::fvmDiv coefficients with given face weights (internal faces); boundary weights irrelevant
void Simple::convectionUpwind(Matrix& M, Field& F, const double* wts)
{
    DM mm = m; FV v = view(F, m); const double* ph = phi;
    double* up = M.upper; double* lo = M.lower; double* dg = M.diag; double* ic = M.ic; double* bc = M.bc;
    const int nc = F.nComp, nB = m.nB, nI = m.nI;
    forEach(nI, [=] __device__(long f) { const double l = -wts[f] * ph[f]; lo[f] += l; up[f] += l + ph[f]; });
    forEach(m.nC, [=] __device__(long c) {
        double s = 0.0;
        for (int k = mm.cfs[c]; k < mm.cfs[c + 1]; ++k) {
            const int f = mm.cf[k]; if (f >= mm.nI) continue;
            const double l = -wts[f] * ph[f];
            if (mm.own[f] == c) s -= l; else s -= (l + ph[f]);
        }
        dg[c] += s;
    });
    forEach(nB, [=] __device__(long j) {
        const double F_ = ph[nI + j];
        for (int c = 0; c < nc; ++c) { double vic, vbc; bcValueCoeffs(mm, v, c, int(j), vic, vbc); ic[c * nB + j] += F_ * vic; bc[c * nB + j] += -F_ * vbc; }
    });
}

// linearUpwind<scalar>::correction as added by gaussConvectionScheme::fvmDiv:
// source -= V*surfaceIntegrate(phi*((Cf - C_up) & grad(psi)_up)); g is the 3*nC cell gradient (layout g[d*nC + cell]).
void Simple::linearUpwindCorrection(Matrix& M, const double* g)
{
    DM mm = m; const double* ph = phi; double* fc = fTmp; double* src = M.source; const int nC = m.nC;
    forEach(m.nF, [=] __device__(long f) {
        if (f >= mm.nI) { fc[f] = 0.0; return; }
        const int cu = ph[f] > 0 ? mm.own[f] : mm.nei[f];
        const bool nb = cu != mm.own[f];
        const double d0 = (nb ? mm.cfN(0, f) : mm.cfc(0, f)) - mm.cc(0, cu), d1 = (nb ? mm.cfN(1, f) : mm.cfc(1, f)) - mm.cc(1, cu), d2 = (nb ? mm.cfN(2, f) : mm.cfc(2, f)) - mm.cc(2, cu);
        fc[f] = ph[f] * (d0 * g[cu] + d1 * g[nC + cu] + d2 * g[2 * nC + cu]);
    });
    forEach(nC, [=] __device__(long cell) { src[cell] -= mm.V[cell] * (faceSum(mm, cell, fc) / mm.V[cell]); });
}

// bounded: - fvm::Sp(fvc::surfaceIntegrate(phi), psi)
void Simple::boundedSp(Matrix& M)
{
    surfaceIntegrate(phi, bTmp);  // bTmp: private scratch (wk* may hold live gradients here)
    DM mm = m; double* dg = M.diag; const double* si = bTmp;
    forEach(m.nC, [=] __device__(long c) { dg[c] -= mm.V[c] * si[c]; });
}

// fvMatrix::relax(alpha)
void Simple::relax(Matrix& M, Field& F, double alpha)
{
    if (alpha <= 0) return;
    DM mm = m; FV v = view(F, m);
    double* dg = M.diag; const double* up = M.upper; const double* lo = M.L(); double* src = M.source; const double* ic = M.ic;
    const int nc = F.nComp, nC = m.nC, nB = m.nB;
    forEach(nC, [=] __device__(long c) {
        const double D0 = dg[c];
        double D = D0, sumOff = 0.0;
        forInternalFaces(mm, c, [&](int f, bool owner) { sumOff += owner ? fabs(up[f]) : fabs(lo[f]); });
        forBoundaryFaces(mm, c, [&](int, int j) {
            double cm = 0.0; for (int q = 0; q < nc; ++q) cm = fmax(cm, fabs(ic[q * nB + j]));
            D += cm;
        });
        D = fmax(fabs(D), sumOff);
        D /= alpha;
        forBoundaryFaces(mm, c, [&](int, int j) {
            double cmn = ic[j]; for (int q = 1; q < nc; ++q) cmn = fmin(cmn, ic[q * nB + j]);
            D -= cmn;
        });
        dg[c] = D;
        for (int q = 0; q < nc; ++q) src[q * nC + c] += (D - D0) * v.I(q, c);
    });
}

// the performance of a solve that reports on the host, in the slot the device solvers write
void Simple::recordHostSolve(SolveState* st, const Perf& P)
{
    const SolveState h{0, P.init, P.fin, 0, 0, 0, P.iters, 0};
    CK(cudaMemcpy(st, &h, sizeof h, cudaMemcpyHostToDevice));
}

// solve component c of M for F (fvMatrix::solveSegregated): diag + internalCoeffs_c, source + boundaryCoeffs_c
void Simple::solveMatrix(Matrix& M, Field& F, int c, const SolverCtl& ctl, bool symmetric, const char* name, bool reuseMatrix)
{
    segregatedSystem(m, M, c, dTmp, bTmp);
    solveSystem(M, dTmp, bTmp, F, c, ctl, symmetric, name, reuseMatrix);
}
// the same with the completed diagonal d and source b of component c given; M supplies the off-diagonals
void Simple::solveSystem(Matrix& M, const double* d, const double* b, Field& F, int c, const SolverCtl& ctl, bool symmetric, const char* name, bool reuseMatrix)
{
    if (int(slotNames.size()) >= int(slots.n)) throw std::runtime_error("too many solves per iteration");
    SolveState* st = slots.p + slotNames.size(); slotNames.push_back(name);
    DM mm = m; const int nC = m.nC;
    double* x = F.in.p + size_t(c) * nC;
    // vector components that change sign across the periodic boundary couple with negated coefficients
    const double *upC = M.upper, *loC = M.asym ? M.lower.p : nullptr;
    if (F.nComp == 3 && m.cyc && m.rs[c] < 0) {
        const size_t nI = m.nI;
        if (perUp.n != nI) { perUp.alloc(nI); perLo.alloc(nI); }
        double *u = perUp, *l = perLo; const double *u0 = M.upper, *l0 = M.L(); const double sc = m.rs[c];
        forEach(m.nI, [=] __device__(long f) { const double s = mm.cyc[f] ? sc : 1.0; u[f] = s * u0[f]; l[f] = s * l0[f]; });
        upC = u; if (loC) loC = l;
    }
    if (pressureSolve && (&F == &p || &F == &pcorr)) {
        if (!symmetric) throw std::runtime_error("external pressure backend requires symmetric matrix");
        recordHostSolve(st, pressureSolve(d, M.upper, b, x, ctl, reuseMatrix));
        return;
    }
    if (ctl.name != "PBiCGStab") { ofs.solveAsync(d, upC, symmetric ? nullptr : loC, b, x, ctl, st, reuseMatrix); return; }
    // PBiCGStab: Jacobi-preconditioned BiCGStab (used only by the tight-tolerance twin tests, where the
    // solution is converged to round-off and the iterate path is irrelevant)
    const double *up = upC, *lo = loC ? loC : upC; csrVal.alloc(2 * size_t(m.nI)); double* val = csrVal;
    forEach(nC, [=] __device__(long cell) {
        for (int k = mm.rowStart[cell]; k < mm.rowStart[cell + 1]; ++k) val[k] = mm.nzUp[k] ? up[mm.nzFace[k]] : lo[mm.nzFace[k]];
    });
    recordHostSolve(st, ls.solve(d, val, b, x, symmetric, ctl));
}

// bound(): psi = max(max(psi, average(max(psi, lower))*pos0(-psi)), lower) when min(psi) < lower
void Simple::bound(Field& F, double lower)
{
    const int nC = m.nC, nB = m.nB; double* in = F.in; double* b = F.b;
    // count of values below lower (device); the update below is skipped when it is zero
    double* nLow = boundCount;
    devSum<1>(long(nC) + nB, [=] __device__(long i, double* a) { const double v = i < nC ? in[i] : b[i - nC]; if (v < lower) a[0] += 1.0; }, nLow);
    // fvc::average(max(vsf, lower)): sum(magSf*interpolate)/sum(magSf) over cell faces
    DM mm = m; double* tmp = boundTmp;
    forEach(nC, [=] __device__(long c) {
        if (*nLow == 0.0) return;   // the average is used only where the field is bounded
        double s = 0.0, a = 0.0;
        for (int k = mm.cfs[c]; k < mm.cfs[c + 1]; ++k) {
            const int f = mm.cf[k];
            const double vf = faceValue(mm, f, [&](int i) { return fmax(in[i], lower); }, [&](long j) { return fmax(b[j], lower); });
            s += mm.magSf[f] * vf; a += mm.magSf[f];
        }
        tmp[c] = s / a;
    });
    forEach(nC, [=] __device__(long c) { if (*nLow == 0.0) return; const double v = in[c]; in[c] = fmax(fmax(v, tmp[c] * (-v >= 0 ? 1.0 : 0.0)), lower); });
    forEach(nB, [=] __device__(long j) { if (*nLow == 0.0) return; b[j] = fmax(b[j], lower); });
}

// ===================================================================== construction / fields
Simple::Simple(const Mesh& mesh, const std::string& caseDir, const std::string& startTime, const CaseConfig& c, const std::string& initDir)
    : hm(mesh), cfg(c), ls((dmesh.upload(mesh), dmesh.view)), ofs(mesh)
{
    m = dmesh.view;
    const int nC = m.nC, nB = m.nB, nF = m.nF;
    if (hm.periodic.on) {
        if (cfg.moving) throw std::runtime_error("periodic half domain: moving meshes are not supported (MRF only)");
        for (int d = 0; d < 3; ++d) if (hm.periodic.sign[d] < 0 && cfg.Omega[d] != 0)
            throw std::runtime_error("periodic half domain: the MRF axis differs from the periodic rotationAxis");
    }
    U.alloc(3, nC, nB); p.alloc(1, nC, nB); k.alloc(1, nC, nB); omega.alloc(1, nC, nB); nut.alloc(1, nC, nB); gam.alloc(1, nC, nB); yF.alloc(1, nC, nB); nuTilda.alloc(1, nC, nB);
    U.gs = cfg.gradU; p.gs = cfg.gradP; k.gs = cfg.gradK; omega.gs = cfg.gradOmega; gam.gs = cfg.gradGamma; nuTilda.gs = cfg.gradNuTilda; nut.gs = yF.gs = cfg.gradDefault;
    Pklim.alloc(nC); Pklim.zero(); pPrevIn.alloc(nC); pPrevB.alloc(nB);
    gradU.alloc(9 * size_t(nC)); gradUb.alloc(9 * size_t(nB)); tGradU.alloc(9 * size_t(nC)); tGradUb.alloc(9 * size_t(nB));
    rAU.alloc(nC); rAtU.alloc(nC); H1c.alloc(nC); HbyA.alloc(3 * size_t(nC)); HbyAb.alloc(3 * size_t(nB)); Hcell.alloc(3 * size_t(nC));
    divU.alloc(nC); S2.alloc(nC); S2b.alloc(nB); GbyNu0.alloc(nC); G.alloc(nC); CDk.alloc(nC); CDkb.alloc(nB);
    F1.alloc(nC); F1b.alloc(nB); F23.alloc(nC); F23b.alloc(nB); gVort.alloc(nC); gS.alloc(nC); gdVdy.alloc(nC);
    dTmp.alloc(nC); bTmp.alloc(nC);
    for (auto* a : {&wk1, &wk2, &wk3, &wk4}) a->alloc(size_t(nC) * 9);
    slots.alloc(cfg.transient ? 16 + size_t(cfg.nOuter) * (6 + cfg.nCorr * (cfg.nNonOrth + 1)) : 64);
    boundCount.alloc(1); boundTmp.alloc(nC);
    if (cfg.iddes) { fdTilda.alloc(nC); fdTilda.zero(); }
    allocMeshArrays();
    phi.alloc(nF);
    selectForcePatches();
    readFields(caseDir + "/" + startTime, initDir);
    // wall distance field: wall fixedValue, other patches zeroGradient
    {
        yF.in.upload(hm.y); yF.b.upload(hm.yB);
        std::vector<int8_t> kd(nB); for (int j = 0; j < nB; ++j) kd[j] = hm.patches[hm.bfacePatch[j]].kind == PatchKind::Wall ? BC_FIXED : BC_ZEROGRAD;
        yF.hkind = kd; yF.kind.upload(kd);
    }
    // IDDESDelta with hmax = maxDeltaxyz (geometric per-cell constants, like the wall distance)
    if (cfg.iddes) {
        std::vector<double> h(nC), d(nC);
        for (int i = 0; i < nC; ++i) {
            h[i] = cfg.deltaCoeff * hm.hFace[i];
            d[i] = std::min(std::max(std::max(cfg.Cw * hm.y[i], cfg.Cw * h[i]), hm.wallSpan[i]), h[i]);
        }
        hmax.upload(h); delta.upload(d);
    }
    // turbulence model construction: bound(k), bound(omega); validate() -> correctNut()
    if (cfg.salsa) bound(nuTilda, cfg.nuTildaMin); else { bound(k, cfg.kMin); bound(omega, cfg.omegaMin); }
    correctNutInitial();
    if (cfg.transient) initTransient();
}

// everything whose size or content depends on the face addressing (rebuilt after a mesh motion)
void Simple::allocMeshArrays()
{
    const int nF = m.nF, nB = m.nB;
    bool used = !cfg.moving;   // a moving mesh needs them again at every step: only if a scheme uses them
    for (const GradSpec& g : {U.gs, p.gs, k.gs, omega.gs, gam.gs, nuTilda.gs, nut.gs, yF.gs, cfg.gradDefault}) used |= g.base == 1;
    if (used) buildLeastSquares();
    phiHbyA.alloc(nF);
    MU.alloc(3, m, true); if (!fast || prec.momentum != 32) MU2.alloc(3, m, true); Mp.alloc(1, m, false); Mk.alloc(1, m, true); Momega.alloc(1, m, true); Mgam.alloc(1, m, true); if (cfg.salsa) Mnu.alloc(1, m, true);
    Mp.ffc.free();
    sTmp.alloc(std::max(2 * size_t(nF), 9 * size_t(nB))); fTmp.alloc(3 * size_t(nF)); fTmp3.alloc(9 * size_t(nB) + 9);
}

// ===================================================================== SIMPLE iteration
bool Simple::converged() const
{
    if (cfg.residualControl.empty() || perf.first.empty()) return false;
    for (auto& [name, tol] : cfg.residualControl) {
        double r = -1;
        if (name == "U") { for (const char* c : {"Ux", "Uy", "Uz"}) if (perf.first.count(c)) r = std::max(r, perf.first.at(c).init); }
        else if (perf.first.count(name)) r = perf.first.at(name).init;
        if (r < 0 || r > tol) return false;
    }
    return true;
}

void Simple::iterateBody()
{
    // simple.loop(): storePrevIter for relaxed fields (p)
    pPrevIn.copyFrom(p.in); pPrevB.copyFrom(p.b);
    stage("S.start");
    if (fast) { fastMomentumAndPressure(); fastTurbulence(); }   // these follow `prec`
    else { momentumAndPressure(); turbulence(); }
    stage("S.end");
}

// One SIMPLE iteration. After a warm-up iteration (lazy allocations, GAMG hierarchy builds) the whole
// iteration, including the solvers' convergence loops, is one CUDA graph: one launch, one host sync to
// read the solver performance. The graph depends on the GAMG agglomeration direction at its start
// (host state); the direction at its end is replayed with it.
void Simple::iterate()
{
    ++iter;
    if (cfg.transient) { timeStep(); return; }
    static const bool noGraph = getenv("GF_NOGRAPH") != nullptr;
    bool graphOk = !noGraph && !timing && !hook && !pressureSolve && nIterDone > 0;
    for (const SolverCtl* c : {&cfg.solU, &cfg.solP, &cfg.solK, &cfg.solOmega, &cfg.solGamma}) graphOk &= c->name != "PBiCGStab";
    if (!graphOk) { slotNames.clear(); iterateBody(); }
    else {
        auto it = iterGraphs.find(ofs.gamgForward);
        if (it == iterGraphs.end()) {
            const bool start = ofs.gamgForward;
            slotNames.clear();
            CK(cudaStreamBeginCapture(curStream(), cudaStreamCaptureModeRelaxed));
            iterateBody();
            cudaGraph_t g; CK(cudaStreamEndCapture(curStream(), &g));
            IterGraph ig; CK(cudaGraphInstantiate(&ig.exec, g, 0)); CK(cudaGraphDestroy(g));
            ig.endForward = ofs.gamgForward; ig.slotNames = slotNames;
            ofs.gamgForward = start;
            it = iterGraphs.emplace(start, std::move(ig)).first;
        }
        CK(cudaGraphLaunch(it->second.exec, curStream()));
        ofs.gamgForward = it->second.endForward; slotNames = it->second.slotNames;
    }
    ++nIterDone;
    readPerformance();
}
void Simple::readPerformance()
{
    // solver performance: one read-back per iteration
    perf = IterPerf{};
    std::vector<SolveState> h(slotNames.size());
    if (!h.empty()) { CK(cudaMemcpyAsync(h.data(), slots.p, h.size() * sizeof(SolveState), cudaMemcpyDeviceToHost, curStream())); CK(cudaStreamSynchronize(curStream())); }
    for (size_t i = 0; i < h.size(); ++i) {
        const Perf P{h[i].init, h[i].fin, h[i].iters};
        if (!perf.first.count(slotNames[i])) perf.first[slotNames[i]] = P;
        perf.all[slotNames[i]].push_back(P);
    }
}
Simple::~Simple() { for (auto& [k, g] : iterGraphs) cudaGraphExecDestroy(g.exec); }

} // namespace gf
