// case_dict.hpp: readers for the dictionary entries that more than one solver interprets.
#pragma once
#include "foam_io.hpp"
#include "solver_ctl.hpp"
#include "vec.hpp"

namespace gf {

bool isOn(const std::string& word);                                 // an OpenFOAM switch that is set
bool switchOr(const Dict& d, const std::string& key, bool dflt);    // switch entry, dflt if absent
// Gauss linear | leastSquares, optionally cellLimited <scheme> 1; `what` names the entry in error messages
GradSpec parseGradScheme(const std::string& scheme, const std::string& what);
// snGrad scheme -> limiter coefficient: < 0 unlimited 'corrected', 0 'uncorrected', else 'limited [corrected] X'
double parseSnGradLimit(const std::string& scheme, const std::string& what, bool allowUncorrected);
SolverCtl parseSolverCtl(const Dict& solverEntry);                  // one entry of fvSolution/solvers
V3 angularVelocity(const V3& axis, double omega);                   // omega about the normalised axis

} // namespace gf
