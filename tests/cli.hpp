// Helpers of the command-line program gfrun.
#pragma once
#include "../src/amgx_pressure.cuh"
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>

namespace gf::cli {
// bad options or an unusable setup: the programs print the message and exit with status 2
struct UsageError : std::runtime_error { using std::runtime_error::runtime_error; };

inline double secondsSince(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); }

// the repository the executable was built in (ROOT/build/NAME)
inline std::filesystem::path repoRoot() { return std::filesystem::read_symlink("/proc/self/exe").parent_path().parent_path(); }
inline std::string defaultAmgxConfig() { return (repoRoot() / "configs/amgx_pressure_fp64.json").string(); }
inline void requireAmgxConfig(const std::string& path)
{
    if (!std::filesystem::is_regular_file(path)) throw UsageError("AMGX configuration not found: " + path);
}

// AMGX in place of the native solver for every pressure solve of `solver` (Simple or PotentialFlow)
template <class Solver>
std::unique_ptr<AmgxPressure> useAmgx(Solver& solver, const Mesh& mesh, const std::string& config, const SolverCtl& ctl)
{
    auto amgx = std::make_unique<AmgxPressure>(mesh, solver.ofs, config, ctl);
    AmgxPressure* a = amgx.get();
    solver.pressureSolve = [a](const double* d, const double* u, const double* b, double* x, const SolverCtl& c, bool reuse) { return a->solve(d, u, b, x, c, reuse); };
    return amgx;
}
} // namespace gf::cli
