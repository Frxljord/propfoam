// gfrun: run GPU CFD with FP64 AMGX pressure by default.
// usage: gfrun CASE [--start T] [--iters N] [--fields-dir DIR] [--post yPlus,wallShearStress,skinFrictionSign,Q,lambda2|all|none] [--timing] [--quiet] [--coloured]
//        [--deg-per-step D] [--preprocess-again] [--of13-image IMAGE]   (rotating cases)
//        [--mover precompute|online|background]   mesh positions: all at startup (default), or computed on the
//        GPU each step, blocking or one step ahead of the solver
//        [--p-smoother Chebyshev] [--cheby-degree N] [--cheby-ratio R] [--fixed-iters]
// Optional --probe-cell ID writes per-iteration cell values to CASE/gf/probe.csv.
// -fastest, -fp64: the precision of each step and the solver choices of configs/fastest or configs/fp64; --settings FILE: those of FILE.
// --p-precision 64|32|16|8: matrix coefficients of the Chebyshev V-cycle (src/mixedmg.cuh).
// --p-backend amgx|exact|chebyshev; --amgx-config CONFIG overrides the bundled config.
// --potential (steady): first solves potential flow with MRF, as OpenFOAM v2512 potentialFoam, and starts from its U. It is written to
// CASE/gf/potential; the start time directory is not changed. --potential-ubcs, --potential-p, --potential-phi: potentialFoam's -initialiseUBCs,
// -writep, and -writephi -writePhi. --potential-backend amgx|native. Each of these implies --potential.
// Writes CASE/gf/{log.csv,forces.csv} and, at the end, OpenFOAM fields in CASE/<time>.
// --fields-dir DIR puts the time directories in DIR/<time> (transient: every write time and the end; steady: the final iteration)
// instead, with links to the case's constant/ and system/ so that DIR opens in ParaView and can be restarted.
// In-situ Farassat 1A (src/acoustics.cuh), writes CASE/gf/acoustics.csv:
//   --acoustic-freq HZ --observer X Y Z [--observer ...] [--acoustic-patch NAME ...] [--sound-speed C]
//   [--acoustic-revs N (steady MRF)] [--acoustic-write-every SAMPLES] [--acoustic-bdf2] [--acoustic-dump]
#include "../src/simple.cuh"
#include "../src/acoustics.cuh"
#include "../src/potential.cuh"
#include "cli.hpp"
#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
using namespace gf;
using namespace gf::cli;

static const char* const USAGE = "usage: gfrun CASE [--start T] [--iters N] [--fields-dir DIR] [--timing] [--quiet] [--coloured] [--strict-pressure]\n       [--potential [--potential-ubcs] [--potential-p] [--potential-phi] [--potential-backend amgx|native]]\n       [-fastest | -fp64 | --settings FILE] [--p-backend amgx|exact|chebyshev] [--p-precision 64|32|16|8] [--amgx-config CONFIG] [--force-patch NAME ...]\n       [--deg-per-step D] [--preprocess-again] [--of13-image IMAGE]\n       [--mover precompute|online|background]\n       [--p-smoother Chebyshev] [--cheby-degree N] [--cheby-ratio R] [--fixed-iters] [--skin-dir X Y Z]\n       [--acoustic-freq HZ --observer X Y Z ... [--acoustic-patch NAME] [--sound-speed C] [--acoustic-revs N] [--acoustic-write-every SAMPLES] [--acoustic-bdf2] [--acoustic-dump] [--acoustic-vtk|--no-acoustic-vtk]] [--no-acoustics]\nSteady MRF runs predict noise by default (100 observers on the half sphere of radius 1.88 m on the x >= 0 side, 20 kHz) unless --no-acoustics.\nDefault pressure solver: FP64 AMGX. --p-backend exact: native OpenFOAM pressure algorithm.\n";

struct RunOptions {
    std::string cs, start = "0", fieldsDir;
    std::vector<std::string> derived;   // --post
    bool postGiven = false;
    std::array<double, 3> skinDir{0, 0, 0}; bool skinDirGiven = false;   // --skin-dir: direction "towards the trailing edge" for skinFrictionSign (default: against the rotation, else from dragDir)
    int iters = -1, forceEvery = 10, probeCell = -1;
    bool strictP = false, timing = false, quiet = false, coloured = false, fixedIters = false, forcePre = false;
    int coarseSweeps = 0, cgVectors = 64; bool pressureCG = false, pressureGuess = false; int pPrecision = 0, sweepsU = 64, sweepsTurb = 64; AssemblyPrecision assembly;   // from the settings file; --p-precision (0: not given)
    std::string settings;   // -fastest, -fp64 or --settings FILE: path of the settings file
    std::string pBackend, amgxConfig, pSmoother;
    int chebyDegree = -1; double chebyRatio = -1;
    double degPerStep = 0;
    std::string nccImage = "microfluidica/openfoam:13", mover = "precompute";
    std::vector<std::string> forcePatches;
    AcousticOptions acoustic;
    bool noAcoustics = false;   // --no-acoustics: skip the default steady-MRF acoustics
    bool potential = false;     // --potential: start from potential flow
    PotentialOptions potentialOpt;
    std::string potentialBackend;
};

static RunOptions parseOptions(int argc, char** argv)
{
    RunOptions o;
    o.cs = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw UsageError("missing value for " + a);
            return argv[++i];
        };
        if (a == "--skin-dir") {
            if (i + 3 >= argc) throw UsageError("--skin-dir needs X Y Z");
            for (double& v : o.skinDir) v = std::stod(argv[++i]);
            o.skinDirGiven = true;
        }
        else if (a == "--observer") {
            if (i + 3 >= argc) throw UsageError("--observer needs X Y Z");
            std::array<double, 3> x;
            for (double& v : x) v = std::stod(argv[++i]);
            o.acoustic.observers.push_back(x);
        }
        else if (a == "--no-acoustics") o.noAcoustics = true;
        else if (a == "--acoustic-vtk") o.acoustic.vtk = 1;
        else if (a == "--no-acoustic-vtk") o.acoustic.vtk = 0;
        else if (a == "--acoustic-bdf2") o.acoustic.bdf2 = true;
        else if (a == "--acoustic-dump") o.acoustic.dump = true;
        else if (a == "--acoustic-freq") o.acoustic.frequency = std::stod(value());
        else if (a == "--acoustic-patch") o.acoustic.patches.push_back(value());
        else if (a == "--sound-speed") o.acoustic.soundSpeed = std::stod(value());
        else if (a == "--acoustic-write-every") o.acoustic.writeEvery = std::stoi(value());
        else if (a == "--acoustic-revs") o.acoustic.revolutions = std::stod(value());
        else if (a == "--start") o.start = value();
        else if (a == "--iters") o.iters = std::stoi(value());
        else if (a == "--fields-dir") o.fieldsDir = value();
        else if (a == "--post") { o.postGiven = true; std::stringstream ss(value()); std::string n; while (std::getline(ss, n, ',')) if (!n.empty() && n != "none") o.derived.push_back(n); }
        else if (a == "--timing") o.timing = true;
        else if (a == "--potential") o.potential = true;
        else if (a == "--potential-ubcs") o.potential = o.potentialOpt.initialiseUBCs = true;
        else if (a == "--potential-p") o.potential = o.potentialOpt.writep = true;
        else if (a == "--potential-phi") o.potential = o.potentialOpt.writephi = o.potentialOpt.writePhi = true;
        else if (a == "--potential-backend") { o.potential = true; o.potentialBackend = value(); }
        else if (a == "--strict-pressure") o.strictP = true;
        else if (a == "--coloured") o.coloured = true;
        else if (a == "-fastest" || a == "--fastest" || a == "-fp64" || a == "--fp64" || a == "--settings") {
            if (!o.settings.empty()) throw UsageError("give only one of -fastest, -fp64 and --settings");
            o.settings = a == "--settings" ? value() : (repoRoot() / "configs" / a.substr(a.find_first_not_of('-'))).string();
        }
        else if (a == "--p-precision") {
            o.pPrecision = std::stoi(value());
            if (o.pPrecision != 64 && o.pPrecision != 32 && o.pPrecision != 16 && o.pPrecision != 8) throw UsageError("--p-precision is 64, 32, 16 or 8");
        }
        else if (a == "--quiet") o.quiet = true;
        else if (a == "--forces-every") o.forceEvery = std::stoi(value());
        else if (a == "--p-smoother") o.pSmoother = value();
        else if (a == "--cheby-degree") o.chebyDegree = std::stoi(value());
        else if (a == "--cheby-ratio") o.chebyRatio = std::stod(value());
        else if (a == "--force-patch") o.forcePatches.push_back(value());
        else if (a == "--probe-cell") o.probeCell = std::stoi(value());
        else if (a == "--fixed-iters") o.fixedIters = true;
        else if (a == "--deg-per-step") o.degPerStep = std::stod(value());
        else if (a == "--preprocess-again") o.forcePre = true;
        else if (a == "--mover") o.mover = value();
        else if (a == "--of13-image") o.nccImage = value();
        else if (a == "--p-backend") o.pBackend = value();
        else if (a == "--amgx-config") o.amgxConfig = value();
        else if (a == "--out" || a == "--write") throw UsageError(a + " was removed: logs and forces go to CASE/gf; use --fields-dir DIR for the time directories");
    }
    if (o.mover != "precompute" && o.mover != "online" && o.mover != "background") throw UsageError("unknown --mover: " + o.mover);
    return o;
}

// The settings file of -fastest, -fp64 or --settings (entries: configs/fastest). Options given explicitly win.
static void applySettings(RunOptions& o, const CaseConfig& cfg)
{
    if (o.settings.empty()) return;
    if (!std::filesystem::is_regular_file(o.settings)) throw UsageError("settings file not found: " + o.settings);
    std::map<std::string, std::string> e{{"pressureSolver", "default"}, {"sweeps", "ordered"}, {"pressureAssembly", "64"}, {"pressureMatrix", "64"}, {"pressureVcycle", "64"}, {"pressureCG", "off"}, {"pressureCGVectors", "64"}, {"pressureGuess", "off"}, {"pressureCoarseSweeps", "case"},
                                         {"momentumAssembly", "64"}, {"momentumSweeps", "64"}, {"turbulenceAssembly", "64"}, {"turbulenceSweeps", "64"}};
    const Dict file = parsePlainDictFile(o.settings);
    auto read = [&](const Dict& d, bool top) {
        for (const auto& [key, entry] : d.entries) {
            if (entry.isDict()) {
                if (!top || (key != "steady" && key != "transient" && key != "moving")) throw UsageError(o.settings + ": unknown block " + key);
            } else if (auto it = e.find(key); it != e.end()) it->second = entry.text();
            else throw UsageError(o.settings + ": unknown entry " + key);
        }
    };
    read(file, true);
    for (const auto& [block, applies] : {std::pair<std::string, bool>{"steady", !cfg.transient}, {"transient", cfg.transient}, {"moving", cfg.moving}})
        for (const auto& [key, entry] : file.entries) if (key == block && entry.isDict() && applies) read(*entry.dict, false);
    auto choice = [&](const std::string& key, const std::vector<std::string>& allowed) {
        const std::string& v = e.at(key); std::string all;
        for (const auto& a : allowed) { if (v == a) return v; all += " " + a; }
        throw UsageError(o.settings + ": " + key + " is one of" + all + ", not " + v);
    };
    auto bits = [&](const std::string& key) { return std::stoi(choice(key, {"64", "32"})); };
    auto needs = [&](bool ok, const std::string& what) { if (!ok) throw UsageError(o.settings + ": " + what); };
    AssemblyPrecision& a = o.assembly;
    a.momentum = bits("momentumAssembly"); a.pressure = bits("pressureAssembly"); a.pressureMatrix = bits("pressureMatrix"); a.turbulence = bits("turbulenceAssembly");
    o.sweepsU = bits("momentumSweeps"); o.sweepsTurb = bits("turbulenceSweeps");
    const int vcycle = std::stoi(choice("pressureVcycle", {"64", "32", "16", "8"}));
    o.pressureCG = choice("pressureCG", {"on", "off"}) == "on"; if (e.at("pressureCoarseSweeps") != "case") o.coarseSweeps = std::stoi(choice("pressureCoarseSweeps", {"1", "2", "3", "4"}));
    o.cgVectors = bits("pressureCGVectors");
    o.pressureGuess = choice("pressureGuess", {"on", "off"}) == "on";
    const bool coloured = choice("sweeps", {"coloured", "ordered"}) == "coloured";
    needs(a.pressureMatrix == 64 || a.pressure == 32, "pressureMatrix 32 needs pressureAssembly 32");
    needs(o.sweepsU == 64 || a.momentum == 32, "momentumSweeps 32 needs momentumAssembly 32");
    needs(o.sweepsTurb == 64 || a.turbulence == 32, "turbulenceSweeps 32 needs turbulenceAssembly 32");
    needs((o.sweepsU == 64 && o.sweepsTurb == 64) || coloured || o.coloured, "FP32 sweeps need sweeps coloured");
    needs(!o.pressureCG || vcycle != 64, "pressureCG on needs pressureVcycle 32, 16 or 8");
    needs(o.cgVectors == 64 || a.pressureMatrix == 32, "pressureCGVectors 32 needs pressureMatrix 32");
    needs(!o.pressureGuess || o.pressureCG, "pressureGuess on needs pressureCG on");
    o.coloured |= coloured;
    const std::string solver = choice("pressureSolver", {"auto", "default", "amgx", "exact", "chebyshev"});
    if (o.pBackend.empty() && o.amgxConfig.empty() && o.pSmoother.empty()) {
        if (solver == "auto" && (!cfg.moving || (vcycle != 64 && o.coloured))) o.pBackend = "chebyshev";   // a moving mesh: the FP64 V-cycle would keep the mesh motion on the CPU
        if (solver != "auto" && solver != "default") o.pBackend = solver;
    }
    if (o.pBackend == "chebyshev" || o.pSmoother == "Chebyshev") { if (!o.pPrecision) o.pPrecision = vcycle; }   // the V-cycle entries are for Chebyshev
    else { o.pressureCG = false; o.coarseSweeps = 0; }
}

// the pressure backend and what it implies for the smoother and the AMGX configuration
static void resolvePressureBackend(RunOptions& o)
{
    std::string& backend = o.pBackend;
    // Preserve explicit native-smoother experiments when the default changes.
    if (backend.empty()) {
        if (!o.amgxConfig.empty()) backend = "amgx";
        else if (!o.pSmoother.empty()) backend = "native";
        else backend = "amgx";
    }
    if (backend != "amgx" && backend != "exact" && backend != "chebyshev" && backend != "native") throw UsageError("unknown pressure backend: " + backend);
    if ((backend == "amgx" && !o.pSmoother.empty()) || (backend != "amgx" && !o.amgxConfig.empty()))
        throw UsageError("AMGX configuration and native pressure smoother/backend options conflict");
    if (backend == "amgx" && (o.chebyDegree != -1 || o.chebyRatio != -1))
        throw UsageError("native Chebyshev controls require --p-backend chebyshev; configure AMGX through --amgx-config");
    if (backend == "exact") o.pSmoother = "DICGaussSeidel";
    if (backend == "chebyshev") {
        o.pSmoother = "Chebyshev";
        if (o.chebyDegree == -1) o.chebyDegree = 3;
        if (o.chebyRatio == -1) o.chebyRatio = 10;
    }
    if (o.pPrecision && o.pPrecision != 64 && o.pSmoother != "Chebyshev") throw UsageError("--p-precision 32|16|8 requires --p-backend chebyshev");
    if (backend == "amgx") {
        if (o.amgxConfig.empty()) o.amgxConfig = defaultAmgxConfig();
        requireAmgxConfig(o.amgxConfig);
    }
}

// --potential: potential flow from the fields of the start time, written to CASE/gf/potential, which is returned.
static std::string potentialInit(const RunOptions& o, const CaseConfig& cfg)
{
    if (cfg.transient || cfg.moving) throw UsageError("--potential is for steady cases");
    std::string backend = o.potentialBackend;
    if (backend.empty()) backend = "amgx";
    if (backend != "amgx" && backend != "native") throw UsageError("unknown --potential-backend: " + backend);
    const auto T0 = std::chrono::steady_clock::now();
    const std::string out = o.cs + "/gf/potential";
    for (const char* name : {"U", "p", "phi", "Phi"}) std::filesystem::remove(out + "/" + name);   // of an earlier run: only this run's fields are read back
    Mesh hm; hm.read(o.cs, "", false);
    PotentialFlow P(hm, o.cs, o.start, o.potentialOpt);
    std::unique_ptr<AmgxPressure> amgx;
    if (backend == "amgx") {
        const std::string config = o.amgxConfig.empty() ? defaultAmgxConfig() : o.amgxConfig;
        requireAmgxConfig(config);
        amgx = useAmgx(P, hm, config, P.solPhi);
    }
    std::printf("potential flow (%s): %zu MRF zone(s), %d non-orthogonal correctors\n", backend.c_str(), P.zones.size(), P.nNonOrth);
    P.solve();
    P.write(out);
    std::printf("potential flow written to %s in %.2f s\n\n", out.c_str(), secondsSince(T0));
    return out;
}

// Rotating case: sets the time step from the angle per step, prepares the sliding mesh and moves it (and the
// case's cell and face numbering) to the start time. Returns the start position in steps.
static long setUpRotation(const RunOptions& o, double tStart, CaseConfig& cfg, Mesh& hm, SlidingMesh& sliding)
{
    double degPerStep = o.degPerStep;
    const double om = mag(cfg.Omega);
    const double fromDt = om * cfg.deltaT * 180 / PI;
    if (degPerStep == 0) {   // from controlDict deltaT, if that is a whole fraction of a revolution
        const double n = std::round(360 / fromDt);
        if (!(n >= 1) || std::fabs(360 / n - fromDt) > 1e-6 * fromDt) {
            char msg[256]; std::snprintf(msg, sizeof msg, "deltaT %g is %g deg per step, which does not divide 360; choose with --deg-per-step", cfg.deltaT, fromDt);
            throw UsageError(msg);
        }
        degPerStep = 360 / n;
    }
    if (!(degPerStep > 0)) throw UsageError("--deg-per-step must be positive");
    cfg.deltaT = degPerStep * PI / 180 / om;
    std::printf("rotating zone %s: %g rad/s, %g deg per step -> deltaT %.10g s (%g steps per revolution)\n",
                cfg.zone.c_str(), om, degPerStep, cfg.deltaT, 360 / degPerStep);
    const long startPosition = std::llround(tStart / cfg.deltaT);
    if (std::fabs(startPosition * cfg.deltaT - tStart) > 1e-6 * cfg.deltaT) {
        char msg[128]; std::snprintf(msg, sizeof msg, "start time %g is not a whole number of steps", tStart);
        throw UsageError(msg);
    }
    const auto root = repoRoot();
    char tag[64]; std::snprintf(tag, sizeof tag, "/gf/ncc_%gdeg", degPerStep);
    sliding.init(hm, cfg.origin, cfg.Omega);
    if (std::getenv("GF_OF13_MOVER")) sliding.preprocess(o.cs + tag, degPerStep, (root / "tools").string(), (root / "build").string(), o.nccImage, o.forcePre);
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
    return startPosition;
}

// the pressure options apply to every pressure solve: p, and in transient runs also pFinal and pcorr
static void applyPressureOptions(const RunOptions& o, CaseConfig& cfg)
{
    std::vector<SolverCtl*> pressureCtls{&cfg.solP};
    if (cfg.transient) { pressureCtls.push_back(&cfg.solPFinal); pressureCtls.push_back(&cfg.solPcorr); }
    for (SolverCtl* c : pressureCtls) {
        // Chebyshev is a GAMG smoother: other solver entries (e.g. PCG for pcorr) take p's GAMG settings
        if (!o.settings.empty() && o.pSmoother == "Chebyshev" && cfg.solP.name != "GAMG") cfg.solP.name = "GAMG";   // e.g. PCG: GAMG defaults, the case's tolerances
        if (o.pSmoother == "Chebyshev" && c->name != "GAMG" && cfg.solP.name == "GAMG") {
            SolverCtl g = cfg.solP; g.tol = c->tol; g.relTol = c->relTol; g.maxIter = c->maxIter; g.minIter = c->minIter; *c = g;
        }
        if (!o.pSmoother.empty()) c->smoother = o.pSmoother;
        if (o.chebyDegree != -1) c->chebyDegree = o.chebyDegree;
        if (o.chebyRatio != -1) c->chebyRatio = o.chebyRatio;
        if (o.pPrecision) c->cyclePrecision = o.pPrecision;
        if (o.coarseSweeps) c->maxPostSweeps = std::min(c->maxPostSweeps, o.coarseSweeps);
        c->cgPrecision = o.cgVectors; c->cycleCG = o.pressureCG && c->cyclePrecision != 64; c->cycleGuess = c->cycleCG && o.pressureGuess;
    }
}

static void printSolvers(const CaseConfig& cfg, bool amgx)
{
    std::printf("solvers: p %s tol %g relTol %g | U %s tol %g relTol %g\n", amgx ? "AMGX" : cfg.solP.name.c_str(), cfg.solP.tol, cfg.solP.relTol, cfg.solU.name.c_str(), cfg.solU.tol, cfg.solU.relTol);
    if (cfg.transient) std::printf("PIMPLE: %s, deltaT %g, %d outer x %d pressure correctors, %d non-orthogonal\n", cfg.bdf2opt ? "BDF2OPT" : cfg.backward ? "backward" : "Euler", cfg.deltaT, cfg.nOuter, cfg.nCorr, cfg.nNonOrth);
    if (amgx) std::printf("pressure solver/smoother: AMGX configuration");
    else {
        if (cfg.transient) std::printf("pressure solvers p / pFinal / pcorr: %s+%s / %s+%s / %s+%s\n", cfg.solP.name.c_str(), cfg.solP.smoother.c_str(),
                                       cfg.solPFinal.name.c_str(), cfg.solPFinal.smoother.c_str(), cfg.solPcorr.name.c_str(), cfg.solPcorr.smoother.c_str());
        std::printf("pressure smoother: %s", cfg.solP.smoother.c_str());
        if (cfg.solP.smoother == "Chebyshev") std::printf(" (degree %d, spectral ratio %g, %d-bit V-cycle)", cfg.solP.chebyDegree, cfg.solP.chebyRatio, cfg.solP.cyclePrecision);
    }
    std::printf("\n");
}

// pressure and viscous force and moment on the force patches
struct Loads {
    double Fp[3] = {0, 0, 0}, Fv[3] = {0, 0, 0}, Mp[3] = {0, 0, 0}, Mv[3] = {0, 0, 0};
    void compute(Simple& S) { S.forces(Fp, Fv, Mp, Mv); }
    double F(int d) const { return Fp[d] + Fv[d]; }
    double M(int d) const { return Mp[d] + Mv[d]; }
};

// log.csv and forces.csv
struct RunLog {
    std::ofstream lg, fo;
    bool transient;
    RunLog(const std::string& dir, bool transient_) : lg(dir + "/log.csv"), fo(dir + "/forces.csv"), transient(transient_)
    {
        lg << "iter,time_s,Ux,Uy,Uz,p,k,omega,gammaInt,itU,itP,itK,itOmega,itGamma,pFinal,pUnconverged,nuTilda,itNuTilda\n";
        fo << (transient ? "iter,Fx,Fy,Fz,Fpz,Fvz,Mx,My,Mz,time,CoMax,uncovered\n" : "iter,Fx,Fy,Fz,Fpz,Fvz,Mx,My,Mz\n");
        fo.precision(10);
    }
    void residuals(Simple& S, double elapsed, const SolverCtl& pCtl)
    {
        auto it = [&](const char* k) { int s = 0; for (auto& p : S.perf.all[k]) s += p.iters; return s; };
        lg << S.iter << ',' << elapsed;
        for (const char* k : {"Ux", "Uy", "Uz", "p", "k", "omega", "gammaInt"}) lg << ',' << S.perf.first[k].init;
        int pUnconverged = 0;
        for (auto& s : S.perf.all["p"]) pUnconverged += !converged(s.fin, s.init, pCtl.tol, pCtl.relTol);
        lg << ',' << it("Ux") << ',' << it("p") << ',' << it("k") << ',' << it("omega") << ',' << it("gammaInt")
           << ',' << S.perf.all["p"].back().fin << ',' << pUnconverged
           << ',' << S.perf.first["nuTilda"].init << ',' << it("nuTilda") << '\n';
    }
    void forces(const Simple& S, const Loads& L, double uncovered)
    {
        fo << S.iter;
        for (int d = 0; d < 3; ++d) fo << ',' << L.F(d);
        fo << ',' << L.Fp[2] << ',' << L.Fv[2];
        for (int d = 0; d < 3; ++d) fo << ',' << L.M(d);
        if (transient) fo << ',' << S.time << ',' << S.courantMax << ',' << uncovered;
        fo << std::endl;
    }
};

// --probe-cell: the values of one cell, every iteration
struct Probe {
    std::ofstream out;
    int cell = -1;
    void open(const std::string& dir, int c, const Mesh& hm)
    {
        if (c >= hm.nCells) throw UsageError("probe cell outside mesh");
        cell = c;
        out.open(dir + "/probe.csv"); out.precision(17);
        out << "iter,Ux,Uy,Uz,p,k,omega,nut,gammaInt,nuTilda\n";
        std::printf("probe cell %d at (%.17g %.17g %.17g)\n", c, hm.C[c], hm.C[hm.nCells + c], hm.C[2 * hm.nCells + c]);
    }
    void write(Simple& S, int nCells)
    {
        if (!out.is_open()) return;
        out << S.iter;
        for (Field* field : {&S.U, &S.p, &S.k, &S.omega, &S.nut, &S.gam, &S.nuTilda})
            for (int c = 0; c < field->nComp; ++c) {
                double value;
                CK(cudaMemcpy(&value, field->in.p + c * nCells + cell, sizeof(double), cudaMemcpyDeviceToHost));
                out << ',' << value;
            }
        out << '\n';
    }
};

static bool residualsFinite(Simple& S)
{
    for (auto& [name, solves] : S.perf.all) for (auto& s : solves)
        if (!std::isfinite(s.init) || !std::isfinite(s.fin)) {
            std::fprintf(stderr, "non-finite %s residual at iteration %d: initial %g, final %g after %d iterations\n", name.c_str(), S.iter, s.init, s.fin, s.iters); return false;
        }
    return true;
}

// --fields-dir: a directory outside the case that holds the time directories. Links to the case's mesh and dictionaries
// make it a case of its own, for ParaView and restarts; whatever already exists there is left alone.
static void prepareFieldsDir(const std::string& dir, const std::string& cs)
{
    namespace fs = std::filesystem;
    std::error_code made;
    fs::create_directories(dir, made);
    if (made) throw UsageError("cannot create --fields-dir " + dir + ": " + made.message());
    if (fs::equivalent(dir, cs)) return;
    for (const char* name : {"constant", "system"}) {
        const fs::path link = fs::path(dir) / name, target = fs::canonical(fs::path(cs) / name);
        if (fs::exists(fs::symlink_status(link))) {
            std::error_code ec;
            if (!fs::equivalent(link, target, ec))
                std::fprintf(stderr, "WARNING: %s exists and is not this case's %s; left as it is\n", link.c_str(), name);
            continue;
        }
        std::error_code ec;
        fs::create_directory_symlink(target, link, ec);
        if (ec) std::fprintf(stderr, "WARNING: cannot link %s (%s); the fields are still written\n", link.c_str(), ec.message().c_str());
    }
    std::ofstream(dir + "/case.foam", std::ios::app);
}

static int run(int argc, char** argv)
{
    RunOptions o = parseOptions(argc, argv);
    const std::string& cs = o.cs;
    const auto T0 = std::chrono::steady_clock::now();
    CaseConfig cfg = readCaseConfig(cs);
    applySettings(o, cfg);
    resolvePressureBackend(o);
    if (!o.fieldsDir.empty()) prepareFieldsDir(o.fieldsDir, cs);   // before the solve: an unusable directory fails here
    if (!o.forcePatches.empty()) cfg.forcePatches = o.forcePatches;
    const std::string initDir = o.potential ? potentialInit(o, cfg) : "";
    Mesh hm; hm.read(cs, cfg.zone);
    if (cfg.moving && hm.periodic.on) throw UsageError("periodic half domain: moving meshes are not supported (MRF only)");
    SlidingMesh sliding;
    const double tStart = std::stod(o.start);
    if (!cfg.moving && o.degPerStep != 0) throw UsageError("--deg-per-step needs a rotating case (constant/dynamicMeshDict)");
    const long startPosition = cfg.moving ? setUpRotation(o, tStart, cfg, hm, sliding) : 0;
    cfg.startTime = tStart;
    for (SolverCtl* c : {&cfg.solU, &cfg.solUFinal}) c->sweepPrecision = o.sweepsU;
    for (SolverCtl* c : {&cfg.solK, &cfg.solKFinal, &cfg.solOmega, &cfg.solOmegaFinal, &cfg.solGamma, &cfg.solGammaFinal}) c->sweepPrecision = o.sweepsTurb;
    applyPressureOptions(o, cfg);
    const int iters = o.iters >= 0 ? o.iters : cfg.transient ? int(std::llround((cfg.endTime - tStart) / cfg.deltaT)) : cfg.endIter - std::stoi(o.start);
    Simple S(hm, cs, o.start, cfg, initDir);
    S.derivedFields = o.derived;
    if (o.skinDirGiven) { S.skinDir = o.skinDir; S.hasSkinDir = true; }
    if (cfg.moving) { S.enableMotion(sliding, hm); S.position = startPosition; }
    const int forceEvery = cfg.transient ? 1 : o.forceEvery;
    const bool amgxBackend = !o.amgxConfig.empty();
    std::unique_ptr<AmgxPressure> amgx;
    if (amgxBackend) {
        amgx = useAmgx(S, hm, o.amgxConfig, cfg.solP);
        amgx->timeStats = o.timing;
        amgx->strict = o.strictP;
        std::printf("AMGX pressure backend: %s (whole-iteration CUDA capture disabled)\n", o.amgxConfig.c_str());
        if (cfg.moving) S.onMeshChange = [&] { if (S.gpu) amgx->rebind(S.m); else amgx->rebind(hm); };
    }
    S.ofs.coloured = o.coloured;
    const bool assembly32 = o.assembly.any32() && S.enableFast(o.assembly);
    if (cfg.moving) {
        S.moverMode = o.mover == "online" ? Simple::MoverMode::Online : o.mover == "background" ? Simple::MoverMode::Background : Simple::MoverMode::Precompute;
        if (!S.gpuMotionPossible() && o.mover != "precompute") throw UsageError("--mover " + o.mover + " needs GPU mesh motion: --p-backend amgx, or -fastest");
        if (S.gpuMotionPossible()) S.prepareGpuMotion();
        else std::printf("mesh motion on the CPU: GPU motion needs --p-backend amgx or -fastest (the other native GAMG solvers agglomerate on the host), and no GAMG for U, k, omega and gammaInt\n");
    }
    S.iter = cfg.transient ? 0 : std::stoi(o.start); S.timing = o.timing && !cfg.transient;
    CK(cudaDeviceSynchronize());
    std::printf("gfrun: %d cells, %d faces | setup (read, geometry, wall distance, upload) %.2f s\n", hm.nCells, hm.nFaces, secondsSince(T0));
    printSolvers(cfg, amgxBackend);
    if (!o.settings.empty()) {
        const AssemblyPrecision a = assembly32 ? o.assembly : AssemblyPrecision{};
        std::printf("settings %s: %s sweeps | assembly: momentum %d, pressure %d, turbulence %d bits%s | pressure: matrix %d, V-cycle %d bits%s\n", o.settings.c_str(), o.coloured ? "coloured" : "ordered",
                    a.momentum, a.pressure, a.turbulence, o.assembly.any32() && !assembly32 ? " (IDDES and mesh motion on the CPU: FP64 only)" : "", a.pressureMatrix, o.pPrecision ? o.pPrecision : 64, cfg.solP.cycleGuess ? ", CG from the previous step's correction" : cfg.solP.cycleCG ? ", CG" : "");
    }

    const std::string outDir = cs + "/gf";
    std::filesystem::create_directories(outDir);
    std::ofstream(cs + "/case.foam", std::ios::app);   // empty marker that opens the case in ParaView
    const std::string timesDir = o.fieldsDir.empty() ? outDir : o.fieldsDir;   // holds the time directories
    RunLog log(outDir, cfg.transient);
    double nextWrite = tStart + cfg.writeDeltaT;
    Probe probe;
    if (o.probeCell >= 0) probe.open(outDir, o.probeCell, hm);
    std::unique_ptr<Acoustics> sound;
    bool defaultAcoustics = false;
    const double omegaMag = std::hypot(cfg.Omega[0], std::hypot(cfg.Omega[1], cfg.Omega[2]));
    if (o.acoustic.frequency == 0 && o.acoustic.observers.empty() && !o.noAcoustics && !cfg.transient && !cfg.moving && cfg.mrf && omegaMag > 0) {
        // Steady MRF run: default F1A prediction on the force patch, 100 observers evenly spread by area over the half sphere
        // of radius 1.88 m centred on the MRF origin, on the x >= 0 side.
        defaultAcoustics = true;
        o.acoustic.frequency = 20000;
        const double R = 1.88, golden = PI * (3 - std::sqrt(5.0));
        const int nObs = 100;
        std::array<double, 3> w, u, v;
        w = {1, 0, 0};   // polar axis of the half sphere
        const int kMin = std::abs(w[0]) < std::abs(w[1]) ? (std::abs(w[0]) < std::abs(w[2]) ? 0 : 2) : (std::abs(w[1]) < std::abs(w[2]) ? 1 : 2);
        std::array<double, 3> e{0, 0, 0}; e[kMin] = 1;
        u = {w[1] * e[2] - w[2] * e[1], w[2] * e[0] - w[0] * e[2], w[0] * e[1] - w[1] * e[0]};
        const double un = std::hypot(u[0], std::hypot(u[1], u[2]));
        for (double& c : u) c /= un;
        v = {w[1] * u[2] - w[2] * u[1], w[2] * u[0] - w[0] * u[2], w[0] * u[1] - w[1] * u[0]};
        for (int i = 0; i < nObs; ++i) {
            const double c = (i + 0.5) / nObs, s = std::sqrt(1 - c * c), t = golden * i;
            std::array<double, 3> x;
            for (int k = 0; k < 3; ++k) x[k] = cfg.origin[k] + R * (c * w[k] + s * (std::cos(t) * u[k] + std::sin(t) * v[k]));
            o.acoustic.observers.push_back(x);
        }
    }
    if (o.acoustic.frequency != 0 || !o.acoustic.observers.empty()) {
        try { sound = std::make_unique<Acoustics>(S, o.acoustic, iters, outDir); }
        catch (const std::exception& ex) {
            if (!defaultAcoustics) throw;
            std::printf("default acoustics skipped: %s (use --no-acoustics to silence)\n", ex.what());
        }
    }
    std::string forceNames; for (const auto& n : S.forcePatchNames) forceNames += " " + n;
    std::printf("forces on patch(es):%s\n", forceNames.c_str());
    const auto t0 = std::chrono::steady_clock::now();
    int done = 0; bool conv = false;
    for (int n = 0; n < iters; ++n) {
        S.iterate(); ++done;
        if (sound) sound->step();
        probe.write(S, hm.nCells);
        if (!residualsFinite(S)) return 1;
        Loads L;
        const bool doF = S.iter % forceEvery == 0 || n == 0 || n + 1 == iters;
        if (doF) L.compute(S);
        const double el = secondsSince(t0);
        log.residuals(S, el, cfg.solP);
        if (doF) log.forces(S, L, cfg.moving ? sliding.stats.uncovered : 0.0);
        auto& P = S.perf.first;
        auto pIters = [&] { int s = 0; for (auto& p : S.perf.all["p"]) s += p.iters; return s; };
        if (cfg.transient && !o.quiet)
            std::printf("t %.6g  %7.2fs  Co %.3g  Ux %.2e p %.2e (it %3d)  Fz %.5f Mz %.6f\n", S.time, el, S.courantMax, P["Ux"].init, P["p"].init, pIters(), L.F(2), L.M(2));
        if (cfg.transient && cfg.writeDeltaT > 0 && S.time > nextWrite - 0.5 * cfg.deltaT) {
            char name[64]; std::snprintf(name, sizeof name, "%.10g", S.time);
            S.write(timesDir + "/" + name); nextWrite += cfg.writeDeltaT;
        }
        if (!cfg.transient && !o.quiet && doF && (S.iter % 50 == 0 || n == 0))
            if (cfg.salsa) std::printf("it %5d  %7.2fs  Ux %.2e p %.2e (it %3d) nuTilda %.2e  Fz %.5f Mz %.6f\n", S.iter, el, P["Ux"].init, P["p"].init, pIters(), P["nuTilda"].init, L.F(2), L.M(2));
            else std::printf("it %5d  %7.2fs  Ux %.2e p %.2e (it %3d) k %.2e w %.2e g %.2e  Fz %.5f Mz %.6f\n", S.iter, el, P["Ux"].init, P["p"].init, pIters(),
                        P["k"].init, P["omega"].init, P["gammaInt"].init, L.F(2), L.M(2));
        if (!o.fixedIters && S.converged()) { conv = true; std::printf("residualControl satisfied at iteration %d\n", S.iter); break; }
    }
    CK(cudaDeviceSynchronize());
    const double tRun = secondsSince(t0);
    std::printf("done: %d iterations in %.2f s (%.2f ms/iter)%s\n", done, tRun, 1e3 * tRun / done, conv ? " [converged]" : "");
    if (cfg.moving) std::printf("mesh motion: %.2f ms/step; NCC %d coupled faces, uncovered %.3g%%\n", 1e3 * S.motionSeconds / done, sliding.stats.nCouples, 100 * sliding.stats.uncovered);
    S.moverReport();
    if (hm.periodic.on) {   // forces.csv holds the simulated half; rotor loads about the axis are twice it
        Loads L; L.compute(S);
        int d = 0; while (hm.periodic.sign[d] < 0) ++d;
        std::printf("half domain: forces.csv holds one half. Full rotor along the %c axis: force %.8g N, moment %.8g N m\n",
                    "xyz"[d], 2 * L.F(d), 2 * L.M(d));
    }
    if (o.timing) { double tot = 0; for (auto& [k, v] : S.stageTime) tot += v; for (auto& [k, v] : S.stageTime) std::printf("  %-12s %8.3f s  %5.1f%%\n", k.c_str(), v, 100 * v / tot); }
    char finalName[64];
    if (cfg.transient) std::snprintf(finalName, sizeof finalName, "%.10g", S.time);
    else std::snprintf(finalName, sizeof finalName, "%d", S.iter);
    const std::string finalDir = (o.fieldsDir.empty() ? cs : o.fieldsDir) + "/" + finalName;
    if (!o.postGiven) S.derivedFields = {"all"};   // the final write carries yPlus, wallShearStress, skinFrictionSign, Q, lambda2 unless --post says otherwise
    S.write(finalDir); std::printf("fields written to %s\n", finalDir.c_str());
    if (sound) { sound->finish(); std::printf("acoustics: %.3f s total\n", sound->seconds); }
    if (amgx) std::printf("AMGX: %d setups %.6f s | %d solves %.6f s (including vector copies) | %d stale-hierarchy retries\n", amgx->setups, amgx->setupSeconds, amgx->solves, amgx->solveSeconds, amgx->retries);
    return 0;
}

int main(int argc, char** argv)
{
    if (argc < 2 || std::string(argv[1]) == "--help") { std::fputs(USAGE, stderr); return argc < 2 ? 2 : 0; }
    try { return run(argc, argv); }
    catch (const UsageError& e) { std::fprintf(stderr, "%s\n", e.what()); return 2; }
}
