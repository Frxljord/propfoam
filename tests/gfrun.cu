// gfrun: run GPU CFD with FP64 AMGX pressure by default.
// usage: gfrun CASE [--start T] [--iters N] [--write DIR] [--timing] [--quiet] [--coloured]
//        [--deg-per-step D] [--preprocess-again] [--of13-image IMAGE]   (rotating cases)
//        [--mover precompute|online|background]   mesh positions: all at startup (default), or computed on the
//        GPU each step, blocking or one step ahead of the solver
//        [--p-smoother Chebyshev] [--cheby-degree N] [--cheby-ratio R] [--fixed-iters]
// Optional --probe-cell ID writes per-iteration cell values to OUT/probe.csv.
// --p-backend amgx|exact|chebyshev; --amgx-config CONFIG overrides the bundled config.
// Writes CASE/gf/{log.csv,forces.csv} and, with --write, OpenFOAM fields at the end.
// In-situ Farassat 1A (src/acoustics.cuh), writes OUT/acoustics.csv:
//   --acoustic-freq HZ --observer X Y Z [--observer ...] [--acoustic-patch NAME ...] [--sound-speed C]
//   [--acoustic-revs N (steady MRF)] [--acoustic-write-every SAMPLES] [--acoustic-bdf2] [--acoustic-dump]
#include "../src/simple.cuh"
#include "../src/acoustics.cuh"
#ifdef GF_AMGX
#include "../src/amgx_pressure.cuh"
#endif
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <cmath>
using namespace gf;

int main(int argc, char** argv)
{
    if (argc < 2 || std::string(argv[1]) == "--help") { std::fprintf(stderr, "usage: gfrun CASE [--start T] [--iters N] [--write DIR] [--timing] [--quiet] [--coloured]\n       [--p-backend amgx|exact|chebyshev] [--amgx-config CONFIG] [--force-patch NAME ...]\n       [--deg-per-step D] [--preprocess-again] [--of13-image IMAGE]\n       [--mover precompute|online|background]\n       [--p-smoother Chebyshev] [--cheby-degree N] [--cheby-ratio R] [--fixed-iters]\n       [--acoustic-freq HZ --observer X Y Z ... [--acoustic-patch NAME] [--sound-speed C] [--acoustic-revs N] [--acoustic-write-every SAMPLES] [--acoustic-bdf2] [--acoustic-dump]]\nDefault build: FP64 AMGX pressure. gfrun_exact: native OpenFOAM pressure algorithm.\n"); return argc < 2 ? 2 : 0; }
    std::string cs = argv[1], start = "0", writeDir, outDir; int iters = -1, forceEvery = 10; bool timing = false, quiet = false, coloured = false;
    std::string pSmoother; int chebyDegree = -1; double chebyRatio = -1;
    bool fixedIters = false; int probeCell = -1;
    std::string amgxConfig, pBackend;
    double degPerStep = 0; bool forcePre = false; std::string nccImage = "microfluidica/openfoam:13";
    AcousticOptions acoustic;
    std::vector<std::string> forcePatchArgs;
    std::string moverName = "precompute";
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--observer") {
            if (i + 3 >= argc) { std::fprintf(stderr, "--observer needs X Y Z\n"); return 2; }
            std::array<double, 3> x;
            for (double& v : x) v = std::stod(argv[++i]);
            acoustic.observers.push_back(x); continue;
        }
        if (a == "--acoustic-bdf2") { acoustic.bdf2 = true; continue; }
        if (a == "--acoustic-dump") { acoustic.dump = true; continue; }
        if (a == "--acoustic-freq" || a == "--acoustic-patch" || a == "--sound-speed" || a == "--acoustic-revs" || a == "--acoustic-write-every") {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); return 2; }
            const std::string v = argv[++i];
            if (a == "--acoustic-freq") acoustic.frequency = std::stod(v);
            else if (a == "--acoustic-patch") acoustic.patches.push_back(v);
            else if (a == "--sound-speed") acoustic.soundSpeed = std::stod(v);
            else if (a == "--acoustic-write-every") acoustic.writeEvery = std::stoi(v);
            else acoustic.revolutions = std::stod(v);
            continue;
        }
        if ((a == "--p-smoother" || a == "--cheby-degree" || a == "--cheby-ratio") && i + 1 >= argc) {
            std::fprintf(stderr, "missing value for %s\n", a.c_str()); return 2;
        }
        if (a == "--start") start = argv[++i];
        else if (a == "--iters") iters = std::stoi(argv[++i]);
        else if (a == "--write") writeDir = argv[++i];
        else if (a == "--timing") timing = true;
        else if (a == "--coloured") coloured = true;
        else if (a == "--quiet") quiet = true;
        else if (a == "--out") outDir = argv[++i];
        else if (a == "--forces-every") forceEvery = std::stoi(argv[++i]);
        else if (a == "--p-smoother") pSmoother = argv[++i];
        else if (a == "--cheby-degree") chebyDegree = std::stoi(argv[++i]);
        else if (a == "--cheby-ratio") chebyRatio = std::stod(argv[++i]);
        else if (a == "--force-patch") { if (i + 1 >= argc) return 2; forcePatchArgs.push_back(argv[++i]); }
        else if (a == "--probe-cell") { if (i + 1 >= argc) return 2; probeCell = std::stoi(argv[++i]); }
        else if (a == "--fixed-iters") fixedIters = true;
        else if (a == "--deg-per-step") { if (i + 1 >= argc) { std::fprintf(stderr,"missing value for --deg-per-step\n"); return 2; } degPerStep = std::stod(argv[++i]); }
        else if (a == "--preprocess-again") forcePre = true;
        else if (a == "--mover") { if (i + 1 >= argc) { std::fprintf(stderr,"missing value for --mover\n"); return 2; } moverName = argv[++i]; }
        else if (a == "--of13-image") { if (i + 1 >= argc) return 2; nccImage = argv[++i]; }
        else if (a == "--p-backend") {
            if (i + 1 >= argc) { std::fprintf(stderr,"missing pressure backend\n"); return 2; }
            pBackend = argv[++i];
        }
        else if (a == "--amgx-config") {
            if (i + 1 >= argc) { std::fprintf(stderr,"missing AMGX config\n"); return 2; }
            amgxConfig = argv[++i];
        }
    }
    if (moverName != "precompute" && moverName != "online" && moverName != "background") { std::fprintf(stderr,"unknown --mover: %s\n",moverName.c_str()); return 2; }
    // Preserve explicit native-smoother experiments when the default changes.
    if (pBackend.empty()) {
        if (!amgxConfig.empty()) pBackend = "amgx";
        else if (!pSmoother.empty()) pBackend = "native";
#ifdef GF_DEFAULT_AMGX
        else pBackend = "amgx";
#else
        else pBackend = "native";
#endif
    }
    if (pBackend != "amgx" && pBackend != "exact" && pBackend != "chebyshev" && pBackend != "native") {
        std::fprintf(stderr,"unknown pressure backend: %s\n",pBackend.c_str()); return 2;
    }
    if ((pBackend == "amgx" && !pSmoother.empty()) || (pBackend != "amgx" && !amgxConfig.empty())) {
        std::fprintf(stderr,"AMGX configuration and native pressure smoother/backend options conflict\n"); return 2;
    }
    if (pBackend == "amgx" && (chebyDegree != -1 || chebyRatio != -1)) {
        std::fprintf(stderr,"native Chebyshev controls require --p-backend chebyshev; configure AMGX through --amgx-config\n"); return 2;
    }
    if (pBackend == "exact") pSmoother = "DICGaussSeidel";
    if (pBackend == "chebyshev") {
        pSmoother = "Chebyshev";
        if (chebyDegree == -1) chebyDegree = 3;
        if (chebyRatio == -1) chebyRatio = 10;
    }
    if (pBackend == "amgx" && amgxConfig.empty()) {
        const auto executable = std::filesystem::read_symlink("/proc/self/exe");
        amgxConfig = (executable.parent_path().parent_path()/"configs/amgx_pressure_fp64.json").string();
    }
#ifndef GF_AMGX
    if (pBackend == "amgx") { std::fprintf(stderr,"build gfrun for AMGX support\n"); return 2; }
#endif
    if (pBackend == "amgx" && !std::filesystem::is_regular_file(amgxConfig)) {
        std::fprintf(stderr,"AMGX configuration not found: %s\n",amgxConfig.c_str()); return 2;
    }
    auto T0 = std::chrono::steady_clock::now();
    CaseConfig cfg = readCaseConfig(cs);
    if (!forcePatchArgs.empty()) cfg.forcePatches = forcePatchArgs;
    Mesh hm; hm.read(cs, cfg.zone);
    if (cfg.moving && hm.periodic.on) { std::fprintf(stderr, "periodic half domain: moving meshes are not supported (MRF only)\n"); return 2; }
    SlidingMesh sliding;
    const double t_start = std::stod(start);
    long startPosition = 0;
    if (!cfg.moving && degPerStep != 0) { std::fprintf(stderr, "--deg-per-step needs a rotating case (constant/dynamicMeshDict)\n"); return 2; }
    if (cfg.moving) {
        const double om = std::sqrt(cfg.Omega[0]*cfg.Omega[0] + cfg.Omega[1]*cfg.Omega[1] + cfg.Omega[2]*cfg.Omega[2]);
        const double fromDt = om * cfg.deltaT * 180 / std::acos(-1.0);
        if (degPerStep == 0) {   // from controlDict deltaT, if that is a whole fraction of a revolution
            const double n = std::round(360 / fromDt);
            if (!(n >= 1) || std::fabs(360 / n - fromDt) > 1e-6 * fromDt) {
                std::fprintf(stderr, "deltaT %g is %g deg per step, which does not divide 360; choose with --deg-per-step\n", cfg.deltaT, fromDt); return 2;
            }
            degPerStep = 360 / n;
        }
        if (!(degPerStep > 0)) { std::fprintf(stderr, "--deg-per-step must be positive\n"); return 2; }
        cfg.deltaT = degPerStep * std::acos(-1.0) / 180 / om;
        std::printf("rotating zone %s: %g rad/s, %g deg per step -> deltaT %.10g s (%g steps per revolution)\n",
                    cfg.zone.c_str(), om, degPerStep, cfg.deltaT, 360 / degPerStep);
        startPosition = std::llround(t_start / cfg.deltaT);
        if (std::fabs(startPosition * cfg.deltaT - t_start) > 1e-6 * cfg.deltaT) { std::fprintf(stderr, "start time %g is not a whole number of steps\n", t_start); return 2; }
        const auto root = std::filesystem::read_symlink("/proc/self/exe").parent_path().parent_path();
        char tag[64]; std::snprintf(tag, sizeof tag, "/gf/ncc_%gdeg", degPerStep);
        sliding.init(hm, cfg.origin, cfg.Omega);
        if (std::getenv("GF_OF13_MOVER")) sliding.preprocess(cs + tag, degPerStep, (root / "tools").string(), (root / "build").string(), nccImage, forcePre);
        else sliding.initMover(degPerStep);
        sliding.setPosition(startPosition, hm);
        if (!sliding.cellPerm().empty()) {
            const int nBaseI = sliding.base().nInternalFaces, nBold = sliding.base().nBFaces();
            cfg.cellPerm = sliding.cellPerm();
            cfg.bfacePerm.resize(hm.nBFaces());
            for (int j = 0; j < hm.nBFaces(); ++j) cfg.bfacePerm[j] = j < nBold ? sliding.facePerm()[nBaseI + j] - nBaseI : j;
        }
        cfg.startRelabelled = sliding.relabelled(startPosition);
        std::printf("NCC at start: %d coupled faces, uncovered area %.3g%% of the interface\n", sliding.stats.nCouples, 100 * sliding.stats.uncovered);
        if (sliding.stats.uncovered > 0.01) std::printf("WARNING: over 1%% of the interface is uncovered; the zone boundary should be a surface of revolution\n");
    }
    cfg.startTime = t_start;
    // the pressure backend applies to every pressure solve: p, and in transient runs also pFinal and pcorr
    std::vector<SolverCtl*> pressureCtls{&cfg.solP};
    if (cfg.transient) { pressureCtls.push_back(&cfg.solPFinal); pressureCtls.push_back(&cfg.solPcorr); }
    for (SolverCtl* c : pressureCtls) {
        // Chebyshev is a GAMG smoother: other solver entries (e.g. PCG for pcorr) take p's GAMG settings
        if (pSmoother == "Chebyshev" && c->name != "GAMG" && cfg.solP.name == "GAMG") {
            SolverCtl g = cfg.solP; g.tol = c->tol; g.relTol = c->relTol; g.maxIter = c->maxIter; g.minIter = c->minIter; *c = g;
        }
        if (!pSmoother.empty()) c->smoother = pSmoother;
        if (chebyDegree != -1) c->chebyDegree = chebyDegree;
        if (chebyRatio != -1) c->chebyRatio = chebyRatio;
    }
    if (iters < 0) iters = cfg.transient ? int(std::llround((cfg.endTime - t_start) / cfg.deltaT)) : cfg.endIter - std::stoi(start);
    Simple S(hm, cs, start, cfg);
    if (cfg.moving) { S.enableMotion(sliding, hm); S.position = startPosition; }
    if (cfg.transient) forceEvery = 1;
#ifdef GF_AMGX
    std::unique_ptr<AmgxPressure> amgx;
    if (!amgxConfig.empty()) {
        amgx = std::make_unique<AmgxPressure>(hm,S.ofs,amgxConfig,cfg.solP);
        amgx->timeStats = timing;
        S.pressureSolve = [&](const double*d,const double*u,const double*b,double*x,const SolverCtl&c,bool reuse) { return amgx->solve(d,u,b,x,c,reuse); };
        std::printf("AMGX pressure backend: %s (whole-iteration CUDA capture disabled)\n",amgxConfig.c_str());
        if (cfg.moving) S.onMeshChange = [&] { if (S.gpu) amgx->rebind(S.m); else amgx->rebind(hm); };
    }
#else
    if (!amgxConfig.empty()) { std::fprintf(stderr,"build gfrun_amgx for AMGX support\n"); return 2; }
#endif
    S.ofs.coloured = coloured;
    if (cfg.moving) {
        S.moverMode = moverName == "online" ? Simple::MoverMode::Online : moverName == "background" ? Simple::MoverMode::Background : Simple::MoverMode::Precompute;
        if (!S.gpuMotionPossible() && moverName != "precompute") { std::fprintf(stderr, "--mover %s needs GPU mesh motion (--p-backend amgx)\n", moverName.c_str()); return 2; }
        if (S.gpuMotionPossible()) S.prepareGpuMotion();
        else std::printf("mesh motion on the CPU: GPU motion needs --p-backend amgx (the native GAMG solvers agglomerate on the host)\n");
    }
    S.iter = cfg.transient ? 0 : std::stoi(start); S.timing = timing && !cfg.transient;
    CK(cudaDeviceSynchronize());
    const double tSetup = std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count();
    std::printf("gfrun: %d cells, %d faces | setup (read, geometry, wall distance, upload) %.2f s\n", hm.nCells, hm.nFaces, tSetup);
    std::printf("solvers: p %s tol %g relTol %g | U %s tol %g relTol %g\n", amgxConfig.empty()?cfg.solP.name.c_str():"AMGX", cfg.solP.tol, cfg.solP.relTol, cfg.solU.name.c_str(), cfg.solU.tol, cfg.solU.relTol);
    if (cfg.transient) std::printf("PIMPLE: %s, deltaT %g, %d outer x %d pressure correctors, %d non-orthogonal\n", cfg.backward ? "backward" : "Euler", cfg.deltaT, cfg.nOuter, cfg.nCorr, cfg.nNonOrth);
    if (!amgxConfig.empty()) std::printf("pressure solver/smoother: AMGX configuration");
    else {
        if (cfg.transient) std::printf("pressure solvers p / pFinal / pcorr: %s+%s / %s+%s / %s+%s\n", cfg.solP.name.c_str(), cfg.solP.smoother.c_str(),
                                       cfg.solPFinal.name.c_str(), cfg.solPFinal.smoother.c_str(), cfg.solPcorr.name.c_str(), cfg.solPcorr.smoother.c_str());
        std::printf("pressure smoother: %s", cfg.solP.smoother.c_str());
        if (cfg.solP.smoother == "Chebyshev") std::printf(" (degree %d, spectral ratio %g)", cfg.solP.chebyDegree, cfg.solP.chebyRatio);
    }
    std::printf("\n");

    if (outDir.empty()) outDir = cs + "/gf";  // use --out for concurrent runs (profiling) so logs are not clobbered
    std::filesystem::create_directories(outDir);
    std::ofstream lg(outDir + "/log.csv"), fo(outDir + "/forces.csv");
    lg << "iter,time_s,Ux,Uy,Uz,p,k,omega,gammaInt,itU,itP,itK,itOmega,itGamma,pFinal,pUnconverged\n";
    fo << (cfg.transient ? "iter,Fx,Fy,Fz,Fpz,Fvz,Mx,My,Mz,time,CoMax,uncovered\n" : "iter,Fx,Fy,Fz,Fpz,Fvz,Mx,My,Mz\n");
    fo.precision(10);
    double nextWrite = t_start + cfg.writeDeltaT;
    std::ofstream probe;
    if (probeCell >= 0) {
        if (probeCell >= hm.nCells) { std::fprintf(stderr, "probe cell outside mesh\n"); return 2; }
        probe.open(outDir + "/probe.csv"); probe.precision(17);
        probe << "iter,Ux,Uy,Uz,p,k,omega,nut,gammaInt\n";
        std::printf("probe cell %d at (%.17g %.17g %.17g)\n", probeCell, hm.C[probeCell], hm.C[hm.nCells+probeCell], hm.C[2*hm.nCells+probeCell]);
    }
    std::unique_ptr<Acoustics> sound;
    if (acoustic.frequency != 0 || !acoustic.observers.empty())
        sound = std::make_unique<Acoustics>(S, acoustic, iters, outDir);
    std::string forceNames; for (const auto& n : S.forcePatchNames) forceNames += " " + n;
    std::printf("forces on patch(es):%s\n", forceNames.c_str());
    auto t0 = std::chrono::steady_clock::now();
    int done = 0; bool conv = false;
    for (int n = 0; n < iters; ++n) {
        S.iterate(); ++done;
        if (sound) sound->step();
        if (probe.is_open()) {
            probe << S.iter;
            for (Field* field : {&S.U, &S.p, &S.k, &S.omega, &S.nut, &S.gam})
                for (int c = 0; c < field->nComp; ++c) {
                    double value;
                    CK(cudaMemcpy(&value, field->in.p + c*hm.nCells + probeCell, sizeof(double), cudaMemcpyDeviceToHost));
                    probe << ',' << value;
                }
            probe << '\n';
        }
        for (auto& [name, solves] : S.perf.all) for (auto& s : solves)
            if (!std::isfinite(s.init) || !std::isfinite(s.fin)) {
                std::fprintf(stderr, "non-finite %s residual at iteration %d\n", name.c_str(), S.iter); return 1;
            }
        double Fp[3] = {0, 0, 0}, Fv[3] = {0, 0, 0}, Mp[3] = {0, 0, 0}, Mv[3] = {0, 0, 0};
        const bool doF = S.iter % forceEvery == 0 || n == 0 || n + 1 == iters;
        if (doF) S.forces(Fp, Fv, Mp, Mv);
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        auto& P = S.perf.first; auto it = [&](const char* k) { int s = 0; for (auto& p : S.perf.all[k]) s += p.iters; return s; };
        lg << S.iter << ',' << el;
        for (const char* k : {"Ux", "Uy", "Uz", "p", "k", "omega", "gammaInt"}) lg << ',' << P[k].init;
        int pUnconverged = 0;
        for (auto& s : S.perf.all["p"])
            pUnconverged += !(s.fin < cfg.solP.tol || (cfg.solP.relTol > 1e-20 && s.fin < cfg.solP.relTol * s.init));
        lg << ',' << it("Ux") << ',' << it("p") << ',' << it("k") << ',' << it("omega") << ',' << it("gammaInt")
           << ',' << S.perf.all["p"].back().fin << ',' << pUnconverged << '\n';
        if (doF) { fo << S.iter; for (int d = 0; d < 3; ++d) fo << ',' << Fp[d] + Fv[d]; fo << ',' << Fp[2] << ',' << Fv[2];
        for (int d = 0; d < 3; ++d) fo << ',' << Mp[d] + Mv[d];
        if (cfg.transient) fo << ',' << S.time << ',' << S.courantMax << ',' << (cfg.moving ? sliding.stats.uncovered : 0.0);
        fo << std::endl; }
        if (cfg.transient && !quiet)
            std::printf("t %.6g  %7.2fs  Co %.3g  Ux %.2e p %.2e (it %3d)  Fz %.5f Mz %.6f\n", S.time, el, S.courantMax, P["Ux"].init, P["p"].init, it("p"), Fp[2] + Fv[2], Mp[2] + Mv[2]);
        if (cfg.transient && cfg.writeDeltaT > 0 && S.time > nextWrite - 0.5 * cfg.deltaT) {
            char name[64]; std::snprintf(name, sizeof name, "%.10g", S.time);
            S.write((writeDir.empty() ? outDir : writeDir) + "/" + name); nextWrite += cfg.writeDeltaT;
        }
        if (!cfg.transient && !quiet && doF && (S.iter % 50 == 0 || n == 0))
            std::printf("it %5d  %7.2fs  Ux %.2e p %.2e (it %3d) k %.2e w %.2e g %.2e  Fz %.5f Mz %.6f\n", S.iter, el, P["Ux"].init, P["p"].init, it("p"),
                        P["k"].init, P["omega"].init, P["gammaInt"].init, Fp[2] + Fv[2], Mp[2] + Mv[2]);
        if (!fixedIters && S.converged()) { conv = true; std::printf("residualControl satisfied at iteration %d\n", S.iter); break; }
    }
    CK(cudaDeviceSynchronize());
    const double tRun = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("done: %d iterations in %.2f s (%.2f ms/iter)%s\n", done, tRun, 1e3 * tRun / done, conv ? " [converged]" : "");
    if (cfg.moving) std::printf("mesh motion: %.2f ms/step; NCC %d coupled faces, uncovered %.3g%%\n", 1e3 * S.motionSeconds / done, sliding.stats.nCouples, 100 * sliding.stats.uncovered);
    S.moverReport();
    if (hm.periodic.on) {   // forces.csv holds the simulated half; rotor loads about the axis are twice it
        double Fp[3], Fv[3], Mp[3], Mv[3]; S.forces(Fp, Fv, Mp, Mv);
        int d = 0; while (hm.periodic.sign[d] < 0) ++d;
        std::printf("half domain: forces.csv holds one half. Full rotor along the %c axis: force %.8g N, moment %.8g N m\n",
                    "xyz"[d], 2 * (Fp[d] + Fv[d]), 2 * (Mp[d] + Mv[d]));
    }
    if (timing) { double tot = 0; for (auto& [k, v] : S.stageTime) tot += v; for (auto& [k, v] : S.stageTime) std::printf("  %-12s %8.3f s  %5.1f%%\n", k.c_str(), v, 100 * v / tot); }
    if (!writeDir.empty()) { S.write(writeDir); std::printf("fields written to %s\n", writeDir.c_str()); }
    if (sound) { sound->finish(); std::printf("acoustics: %.3f s total\n", sound->seconds); }
#ifdef GF_AMGX
    if (amgx) std::printf("AMGX: %d setups %.6f s | %d solves %.6f s (including vector copies) | %d stale-hierarchy retries\n",amgx->setups,amgx->setupSeconds,amgx->solves,amgx->solveSeconds,amgx->retries);
#endif
    return 0;
}
