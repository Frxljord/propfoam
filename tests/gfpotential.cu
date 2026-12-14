// gfpotential: potentialFoam on the GPU, with MRF. Initialises U (and optionally p) of a steady case.
// usage: gfpotential CASE [-initialiseUBCs] [-writep] [-writephi] [-writePhi] [-pName NAME]
//        [--start T] [--write DIR] [--p-backend amgx|native] [--amgx-config CONFIG]
// Like potentialFoam, the fields are written into the start time directory (U is overwritten) unless --write is given.
#include "../src/potential.cuh"
#ifdef GF_AMGX
#include "../src/amgx_pressure.cuh"
#endif
#include <chrono>
#include <cstdio>
#include <filesystem>
using namespace gf;

// startFrom / startTime of controlDict, as Time does
static std::string startTimeOf(const std::string& cs)
{
    const Dict d = parseDictFile(cs + "/system/controlDict");
    const std::string from = d.wordOr("startFrom", "startTime");
    if (from == "startTime") return d.find("startTime") ? d.at("startTime").tokens.at(0).s : "0";
    if (from != "latestTime" && from != "firstTime") throw std::runtime_error("unsupported startFrom " + from);
    std::string best; double v = 0;
    for (auto& e : std::filesystem::directory_iterator(cs)) {
        if (!e.is_directory()) continue;
        const std::string n = e.path().filename().string();
        size_t used = 0; double t;
        try { t = std::stod(n, &used); } catch (const std::exception&) { continue; }
        if (used != n.size()) continue;
        if (best.empty() || (from == "latestTime" ? t > v : t < v)) { best = n; v = t; }
    }
    if (best.empty()) throw std::runtime_error("no time directory in " + cs);
    return best;
}

int main(int argc, char** argv)
{
    const char* usage = "usage: gfpotential CASE [-initialiseUBCs] [-writep] [-writephi] [-writePhi] [-pName NAME]\n"
                        "       [--start T] [--write DIR] [--p-backend amgx|native] [--amgx-config CONFIG]\n"
                        "amgx (default when built with AMGX): FP64 AMGX with the case's tolerances; native: the case's own solver as in OpenFOAM.\n";
    std::string cs, start, writeDir, backend, amgxConfig;
    PotentialOptions opt;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a.rfind("--", 0) == 0) a = a.substr(1);   // OpenFOAM's single-dash spelling is accepted for every option
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + std::string(argv[i]));
            return argv[++i];
        };
        try {
            if (a == "-help") { std::fputs(usage, stdout); return 0; }
            else if (a == "-initialiseUBCs") opt.initialiseUBCs = true;
            else if (a == "-writep") opt.writep = true;
            else if (a == "-writephi") opt.writephi = true;
            else if (a == "-writePhi") opt.writePhi = true;
            else if (a == "-pName") opt.pName = value();
            else if (a == "-case") cs = value();
            else if (a == "-start") start = value();
            else if (a == "-write") writeDir = value();
            else if (a == "-p-backend") backend = value();
            else if (a == "-amgx-config") amgxConfig = value();
            else if (a[0] != '-' && cs.empty()) cs = a;
            else { std::fprintf(stderr, "unknown option %s\n%s", argv[i], usage); return 2; }
        } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 2; }
    }
    if (cs.empty()) { std::fputs(usage, stderr); return 2; }
#ifdef GF_AMGX
    if (backend.empty()) backend = "amgx";
#else
    if (backend.empty()) backend = "native";
    if (backend == "amgx") { std::fprintf(stderr, "build gfpotential for AMGX support\n"); return 2; }
#endif
    if (backend != "amgx" && backend != "native") { std::fprintf(stderr, "unknown pressure backend: %s\n", backend.c_str()); return 2; }
    try {
        const auto T0 = std::chrono::steady_clock::now();
        auto since = [](std::chrono::steady_clock::time_point t) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); };
        if (start.empty()) start = startTimeOf(cs);
        Mesh hm; hm.read(cs, "", false);
        PotentialFlow S(hm, cs, start, opt);
#ifdef GF_AMGX
        std::unique_ptr<AmgxPressure> amgx;
        if (backend == "amgx") {
            if (amgxConfig.empty())
                amgxConfig = (std::filesystem::read_symlink("/proc/self/exe").parent_path().parent_path() / "configs/amgx_pressure_fp64.json").string();
            if (!std::filesystem::is_regular_file(amgxConfig)) { std::fprintf(stderr, "AMGX configuration not found: %s\n", amgxConfig.c_str()); return 2; }
            amgx = std::make_unique<AmgxPressure>(hm, S.ofs, amgxConfig, S.solPhi);
            S.pressureSolve = [&](const double* d, const double* u, const double* b, double* x, const SolverCtl& c, bool reuse) { return amgx->solve(d, u, b, x, c, reuse); };
        }
#endif
        CK(cudaDeviceSynchronize());
        std::printf("gfpotential: %d cells, %d faces, %zu MRF zone(s), %d non-orthogonal correctors | setup %.2f s\n\nCalculating potential flow\n",
                    hm.nCells, hm.nFaces, S.zones.size(), S.nNonOrth, since(T0));
        const auto T1 = std::chrono::steady_clock::now();
        S.solve();
        CK(cudaDeviceSynchronize());
        const double tSolve = since(T1);
        const auto T2 = std::chrono::steady_clock::now();
        const std::string out = writeDir.empty() ? cs + "/" + start : writeDir;
        S.write(out);
        std::printf("\nwritten to %s\nsolve %.2f s, write %.2f s, total %.2f s\nEnd\n", out.c_str(), tSolve, since(T2), since(T0));
    } catch (const std::exception& e) { std::fprintf(stderr, "gfpotential: %s\n", e.what()); return 1; }
    return 0;
}
