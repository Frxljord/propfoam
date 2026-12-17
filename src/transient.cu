// transient.cu: PIMPLE time stepping (pimpleFoam v2512 sequence) and the moving mesh.
// Per time step: store old times; rotate and re-stitch the mesh; phi from the face velocity Uf, made
// divergence-free (correctPhi) and relative to the mesh; then nOuterCorrectors x { UEqn, nCorrectors x pEqn,
// turbulence (final outer corrector only unless turbOnFinalIterOnly no) }.
#include "simple.cuh"
#include "fvops.cuh"

#include <chrono>
#include <cmath>
#include <cstring>

namespace gf {

void motionLap(const char* name);

void Simple::enableMotion(SlidingMesh& s, Mesh& stitched)
{
    if (!cfg.moving) throw std::runtime_error("enableMotion: case has no dynamicMeshDict");
    if (&stitched != &hm) throw std::runtime_error("enableMotion: Simple must be built on the stitched mesh");
    sliding = &s; movingMesh = &stitched;
    faceBase.upload(s.baseFace());
    makeFaceVelocity();
    Uf0.copyFrom(Uf);
    if (cfg.backward || cfg.bdf2opt) Uf00.copyFrom(Uf);   // the older levels only where the time scheme reads them
    if (cfg.bdf2opt) Uf000.copyFrom(Uf);
}

void Simple::initTransient()
{
    const size_t nC = m.nC, nB = m.nB;
    U0.alloc(3 * nC); U00.alloc(3 * nC); U000.alloc(3 * nC); Ub0.alloc(3 * nB); Ub00.alloc(3 * nB); Ub000.alloc(3 * nB);
    for (auto* a : {&k0, &k00, &k000, &om0, &om00, &om000, &ga0, &ga00, &ga000, &nt0, &nt00, &nt000}) a->alloc(nC);
    phi0.alloc(m.nF); phi00.alloc(m.nF); phi000.alloc(m.nF); ddtFlux.alloc(m.nF);
    phi0.copyFrom(phi); phi00.copyFrom(phi); phi000.copyFrom(phi);
    meshPhi.alloc(m.nF); meshPhi.zero();
    U0.copyFrom(U.in); Ub0.copyFrom(U.b); k0.copyFrom(k.in); om0.copyFrom(omega.in); ga0.copyFrom(gam.in); nt0.copyFrom(nuTilda.in);
    time = cfg.startTime;
}

void Simple::storeOldTimes()
{
    U000.copyFrom(U00); Ub000.copyFrom(Ub00); k000.copyFrom(k00); om000.copyFrom(om00); ga000.copyFrom(ga00); nt000.copyFrom(nt00);
    U00.copyFrom(U0); Ub00.copyFrom(Ub0); k00.copyFrom(k0); om00.copyFrom(om0); ga00.copyFrom(ga0); nt00.copyFrom(nt0);
    U0.copyFrom(U.in); Ub0.copyFrom(U.b); k0.copyFrom(k.in); om0.copyFrom(omega.in); ga0.copyFrom(gam.in); nt0.copyFrom(nuTilda.in);
    if (cfg.moving) { if (Uf000.n) Uf000.copyFrom(Uf00); if (Uf00.n) Uf00.copyFrom(Uf0); Uf0.copyFrom(Uf); }
    else { phi000.copyFrom(phi00); phi00.copyFrom(phi0); phi0.copyFrom(phi); }
}

// fvm::ddt(psi): Euler, backward or BDF2OPT (constant time step, cell volumes constant under rigid rotation)
void Simple::ddt(Matrix& M, int nComp, const double* old, const double* oldOld, const double* old3)
{
    DM mm = m; double* dg = M.diag; double* src = M.source; const int nC = m.nC;
    const double rDt = 1.0 / cfg.deltaT, c = ddtC, c0 = ddtC0, c00 = ddtC00, c000 = ddtC000;
    forEach(nC, [=] __device__(long i) {
        const double rv = rDt * mm.V[i];
        dg[i] += c * rv;
        for (int q = 0; q < nComp; ++q) src[q * nC + i] += rv * (c0 * old[q * nC + i] - c00 * oldOld[q * nC + i] + c000 * old3[q * nC + i]);
    });
}

// Uf = interpolate(U), normal component replaced by the flux (phi must be absolute)
void Simple::makeFaceVelocity()
{
    if (Uf.n != 3 * size_t(m.nF)) Uf.alloc(3 * size_t(m.nF));
    DM mm = m; const int nC = m.nC, nB = m.nB, nF = m.nF;
    const double *ui = U.in, *ub = U.b, *ph = phi; double* uf = Uf;
    forEach(nF, [=] __device__(long f) {
        double u[3], nu = 0;
        for (int d = 0; d < 3; ++d) {
            u[d] = faceValue(mm, f, [&](int c) { return ui[d * nC + c]; }, [&](long j) { return ub[d * nB + j]; });
            nu += mm.nf(d, f) * u[d];
        }
        const double corr = ph[f] / mm.magSf[f] - nu;
        for (int d = 0; d < 3; ++d) uf[d * nF + f] = u[d] + mm.nf(d, f) * corr;
    });
}

// moving mesh, after a pressure corrector: Uf from the absolute flux, then the flux relative to the mesh
void Simple::makeRelative(bool lastOfStep)
{
    if (lastOfStep) makeFaceVelocity();   // only the next step uses it
    double* ph = phi; const double* mf = meshPhi;
    forEach(m.nF, [=] __device__(long f) { ph[f] -= mf[f]; });
}

// absolute flux on the new mesh (OpenFOAM-13 motionCorrector): Sf & Uf, then correctUphiBCs: where U fixes
// the value, the flux of the boundary velocity
void Simple::fluxFromFaceVelocity()
{
    DM mm = m; const int nB = m.nB, nF = m.nF;
    const double *uf = Uf, *ub = U.b; const int8_t* uk = U.kind; double* ph = phi;
    forEach(nF, [=] __device__(long f) {
        const bool fixedU = f >= mm.nI && (uk[f - mm.nI] == BC_FIXED || uk[f - mm.nI] == BC_SLIPMOVE);
        double s = 0;
        for (int d = 0; d < 3; ++d) s += mm.sf(d, f) * (fixedU ? ub[d * nB + f - mm.nI] : uf[d * nF + f]);
        ph[f] = s;
    });
}

// CorrectPhi: laplacian(1, pcorr) == div(phi) (absolute flux), pcorr = 0 where p is prescribed
void Simple::correctFlux()
{
    const int nC = m.nC, nB = m.nB, nF = m.nF;
    if (pcorr.in.n != size_t(nC)) {
        pcorr.alloc(1, nC, nB);
        std::vector<int8_t> kd(nB);
        for (int j = 0; j < nB; ++j) kd[j] = fixedLike(p.hkind[j]) ? BC_FIXED : BC_ZEROGRAD;
        pcorr.hkind = kd; pcorr.kind.upload(kd); pcorr.gs = cfg.gradP;
    }
    pcorr.in.zero(); pcorr.b.zero();
    DM mm = m; double* gMSf = sTmp;
    // diffusivity 1/A of a pure time derivative (deltaT), as used by the pressure corrector's scale
    const double dt = cfg.deltaT;
    forEach(nF, [=] __device__(long f) { gMSf[f] = dt * mm.magSf[f]; });
    surfaceIntegrate(phi, wk4);
    for (int nc = 0; nc <= cfg.nNonOrth; ++nc) {
        gradField(pcorr, wk3, fTmp3);
        Mp.zero();
        laplacian(Mp, 0, pcorr, gMSf, 1.0, true, wk3);
        double* src = Mp.source; const double* dv = wk4;
        forEach(nC, [=] __device__(long c) { src[c] += mm.V[c] * dv[c]; });
        solveMatrix(Mp, pcorr, 0, cfg.solPcorr, true, "pcorr", nc > 0);
        evaluateBCs(pcorr);
    }
    subtractMatrixFlux(m, Mp, pcorr.in, phi, phi);
}

// movingWallVelocity: rotating walls get the velocity of their face centres over the step, with the normal
// component set so that the wall flux equals the mesh flux
void Simple::movingWallVelocity(double dTheta)
{
    if (!movingWall.n) {   // set up before the first motion, while the host mesh is current
        std::vector<int8_t> wall(m.nB, 0);
        for (auto& pp : hm.patches) if (pp.kind == PatchKind::Wall) for (int i = 0; i < pp.size; ++i)
            wall[pp.bstart + i] = sliding->base().zoneCell[sliding->base().owner[sliding->base().nInternalFaces + pp.bstart + i]] && U.hkind[pp.bstart + i] == BC_FIXED;
        movingWall.upload(wall);
    }
    const double om = mag(cfg.Omega);
    const V3 axis{cfg.Omega[0] / om, cfg.Omega[1] / om, cfg.Omega[2] / om}, origin = cfg.origin;
    const double c = std::cos(-dTheta), s = std::sin(-dTheta), rDt = 1.0 / cfg.deltaT;
    DM mm = m; double* ub = U.b; const double* mf = meshPhi; const int8_t* iw = movingWall; const int nB = m.nB;
    forEach(nB, [=] __device__(long j) {
        if (!iw[j]) return;
        const int f = mm.nI + int(j);
        const V3 r = sub(mm.faceCentre(f), origin);
        const V3 q = rotateAbout(r, origin, axis, c, s, true);   // position at the start of the step
        double u[3] = {(r[0] - q[0]) * rDt, (r[1] - q[1]) * rDt, (r[2] - q[2]) * rDt}, un = 0;
        for (int d = 0; d < 3; ++d) un += mm.nf(d, f) * u[d];
        const double corr = mf[f] / mm.magSf[f] - un;
        for (int d = 0; d < 3; ++d) ub[d * nB + j] = u[d] + mm.nf(d, f) * corr;
    });
    CK(cudaStreamSynchronize(curStream()));
}

// movingWallSlipVelocity on the interface boundary faces: normal velocity = mesh flux / area
void Simple::updateSlipWalls()
{
    DM mm = m; double* ref = U.ref; const double* mf = meshPhi; const int8_t* uk = U.kind; const int nB = m.nB;
    forEach(nB, [=] __device__(long j) {
        if (uk[j] != BC_SLIPMOVE) return;
        const int f = mm.nI + int(j);
        const double un = mf[f] / (mm.magSf[f] + 1e-300);
        for (int d = 0; d < 3; ++d) ref[d * nB + j] = mm.nf(d, f) * un;
    });
}

void Simple::moveMesh()
{
    const auto t0 = std::chrono::steady_clock::now();
    const bool before = sliding->relabelled(position);
    ++position;
    const bool halfTurn = sliding->relabelled(position) != before;
    if (halfTurn) relabel();
    // face velocities are carried over by base-mesh face index (coupled faces are rebuilt below)
    const int oldF = m.nF;
    std::swap(faceBase, faceBaseOld); std::swap(Uf0, UfOld); std::swap(Uf00, UfOld0); std::swap(Uf000, UfOld00);
    if (gpu) assembleOnGpu();
    else {
        const int oldB = m.nB;
        sliding->setPosition(position, *movingMesh);
        if (hm.nBFaces() != oldB) throw std::runtime_error("NCC: number of interface boundary faces changed between positions");
        CK(cudaDeviceSynchronize());
        dmesh.upload(hm); m = dmesh.view;
        // the linear solvers hold the face addressing: rebuild in place
        // (GAMG's agglomeration direction is a static in OpenFOAM: it survives mesh changes)
        const bool coloured = ofs.coloured, forward = ofs.gamgForward;
        ofs.~OFSolvers(); new (&ofs) OFSolvers(hm); ofs.coloured = coloured; ofs.gamgForward = forward;
        faceBase.upload(sliding->baseFace());
        meshPhi.upload(sliding->meshFlux(cfg.deltaT));
    }
    allocMeshArrays();
    if (fast) updateFast();
    motionLap("least squares, arrays");
    const int nF = m.nF, nC = m.nC, nB = m.nB, nBase = sliding->base().nFaces;
    phi.alloc(nF); ddtFlux.alloc(nF); Uf0.alloc(3 * size_t(nF)); if (UfOld0.n) Uf00.alloc(3 * size_t(nF)); if (UfOld00.n) Uf000.alloc(3 * size_t(nF));
    faceWhere.alloc(nBase);
    {
        int* where = faceWhere; const int* old = faceBaseOld;
        DArray<int> image;
        if (halfTurn) image.upload(sliding->facePerm());
        const int* img = halfTurn ? image.p : nullptr;
        forEach(nBase, [=] __device__(long i) { where[i] = -1; });
        forEach(oldF, [=] __device__(long f) { if (old[f] >= 0) where[img ? img[old[f]] : old[f]] = int(f); });
        CK(cudaDeviceSynchronize());
    }
    auto remap = [&](const DArray<double>& old, const double* uc, const double* ub, DArray<double>& out) {
        // faces without a predecessor start from the interpolated cell velocity
        DM mm = m; const double* o = old; double* h = out; const int *now = faceBase, *where = faceWhere;
        forEach(nF, [=] __device__(long f) {
            const int base = now[f], src = base >= 0 ? where[base] : -1;
            for (int d = 0; d < 3; ++d) {
                double v;
                if (src >= 0) v = o[size_t(d) * oldF + src];
                else if (f < mm.nI) v = faceLerp(mm, f, uc[size_t(d) * nC + mm.own[f]], mm.sg(d, f) * uc[size_t(d) * nC + mm.nei[f]]);
                else v = ub[size_t(d) * nB + f - mm.nI];
                h[size_t(d) * nF + f] = v;
            }
        });
    };
    remap(UfOld, U0, Ub0, Uf0);
    if (UfOld0.n) remap(UfOld0, U00, Ub00, Uf00);
    if (UfOld00.n) remap(UfOld00, U000, Ub000, Uf000);
    Uf.copyFrom(Uf0);
    movingWallVelocity(mag(cfg.Omega) * cfg.deltaT);
    updateSlipWalls();
    evaluateBCs(U); evaluateBCs(p);
    motionLap("face velocity remap");
    if (onMeshChange) onMeshChange();
    motionLap("AMGX rebind");
    CK(cudaDeviceSynchronize());
    motionSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// fvc::ddtCorr(U, phi) [static mesh] or fvc::ddtCorr(U, Uf) [moving mesh], without the interpolate(rAU) factor
void Simple::computeDdtFlux()
{
    DM mm = m; const int nC = m.nC, nB = m.nB, nF = m.nF;
    const bool moving = cfg.moving, bdf2 = ddtC00 != 0, bdf3 = ddtC000 != 0;
    const double *u0 = U0, *u00 = U00, *b0 = Ub0, *b00 = Ub00, *p0 = phi0, *p00 = phi00, *f0 = Uf0, *f00 = Uf00;
    const double *u000 = U000, *b000 = Ub000, *p000 = phi000, *f000 = Uf000;
    const int8_t* uk = U.kind; double* out = ddtFlux;
    const double rDt = 1.0 / cfg.deltaT, c0 = ddtC0, c00 = ddtC00, c000 = ddtC000;
    forEach(nF, [=] __device__(long f) {
        // coefficient is zero where U is prescribed (v2512); OpenFOAM-13 (moving mesh) zeroes every
        // non-coupled boundary face
        if (f >= mm.nI && (moving || (uk[f - mm.nI] != BC_ZEROGRAD && uk[f - mm.nI] != BC_CALC))) { out[f] = 0; return; }
        double flux0 = 0, flux00 = 0, flux000 = 0, old0 = 0, old00 = 0, old000 = 0;
        for (int d = 0; d < 3; ++d) {
            double a, b = 0, e = 0;
            if (f < mm.nI) {
                const int P = mm.own[f], N = mm.nei[f];
                const double s = mm.sg(d, f);
                a = mm.w[f] * (u0[d * nC + P] - s * u0[d * nC + N]) + s * u0[d * nC + N];
                if (bdf2) b = mm.w[f] * (u00[d * nC + P] - s * u00[d * nC + N]) + s * u00[d * nC + N];
                if (bdf3) e = mm.w[f] * (u000[d * nC + P] - s * u000[d * nC + N]) + s * u000[d * nC + N];
            } else { a = b0[d * nB + f - mm.nI]; if (bdf2) b = b00[d * nB + f - mm.nI]; if (bdf3) e = b000[d * nB + f - mm.nI]; }
            flux0 += mm.sf(d, f) * a; flux00 += mm.sf(d, f) * b; flux000 += mm.sf(d, f) * e;
            if (moving) { old0 += mm.sf(d, f) * f0[d * nF + f]; if (bdf2) old00 += mm.sf(d, f) * f00[d * nF + f]; if (bdf3) old000 += mm.sf(d, f) * f000[d * nF + f]; }
        }
        if (!moving) { old0 = p0[f]; old00 = bdf2 ? p00[f] : 0.0; old000 = bdf3 ? p000[f] : 0.0; }
        const double corr0 = old0 - flux0;
        const double coeff = 1.0 - fmin(fabs(corr0) / (fabs(old0) + SMALL), 1.0);
        out[f] = coeff * rDt * (c0 * corr0 - c00 * (old00 - flux00) + c000 * (old000 - flux000));
    });
    CK(cudaStreamSynchronize(curStream()));
}

// max Courant number of the (relative) flux
void Simple::courant()
{
    DM mm = m; const double* ph = phi; double* s = bTmp;
    forEach(m.nC, [=] __device__(long c) {
        double a = 0;
        for (int q = mm.cfs[c]; q < mm.cfs[c + 1]; ++q) a += fabs(ph[mm.cf[q]]);
        s[c] = 0.5 * a / mm.V[c];
    });
    // maxima of chunks on the GPU, so that only those are downloaded
    constexpr int CH = 1024; const int n = m.nC, nc = (n + CH - 1) / CH; double* mx = dTmp;
    forEach(nc, [=] __device__(long q) { double v = 0; for (long c = q * CH; c < n && c < (q + 1) * CH; ++c) v = fmax(v, s[c]); mx[q] = v; });
    std::vector<double> h(nc); CK(cudaMemcpyAsync(h.data(), mx, nc * sizeof(double), cudaMemcpyDeviceToHost, curStream())); CK(cudaStreamSynchronize(curStream()));
    courantMax = 0;
    for (double v : h) courantMax = std::max(courantMax, v);
    courantMax *= cfg.deltaT;
}

void Simple::timeStep()
{
    if (cfg.moving && !sliding) throw std::runtime_error("moving mesh case: call enableMotion() first");
    time += cfg.deltaT;
    storeOldTimes(); nPSolves = 0;
    // backward needs two old levels: first step is Euler. BDF2OPT = (1-theta) BDF2 + theta BDF3 needs three: its
    // second step is plain BDF2
    const bool bdf2 = cfg.backward && nSteps > 0, opt = cfg.bdf2opt && nSteps > 1;
    const double th = opt ? cfg.bdf2optTheta : 0.0;
    ddtC = bdf2 ? 1.5 + th / 3 : 1.0; ddtC0 = bdf2 ? 2.0 + th : 1.0; ddtC00 = bdf2 ? 0.5 + th : 0.0; ddtC000 = th / 3;
    slotNames.clear();
    if (cfg.moving) {
        moveMesh();
        fluxFromFaceVelocity();
        if (cfg.correctPhi) correctFlux();
        DM mm = m; double* ph = phi; const double* mf = meshPhi;
        forEach(mm.nF, [=] __device__(long f) { ph[f] -= mf[f]; });
    }
    computeDdtFlux();
    for (int o = 0; o < cfg.nOuter; ++o) {
        finalOuter = o == cfg.nOuter - 1;
        pPrevIn.copyFrom(p.in); pPrevB.copyFrom(p.b);
        stage("S.start");
        if (fast) fastMomentumAndPressure(); else momentumAndPressure();
        if (finalOuter || !cfg.turbOnFinalOnly) { if (fast) fastTurbulence(); else turbulence(); }
        stage("S.end");
    }
    courant();
    ++nSteps;
    readPerformance();
}

} // namespace gf
