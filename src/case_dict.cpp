// case_dict.cpp: see case_dict.hpp.
#include "case_dict.hpp"

namespace gf {

bool isOn(const std::string& w) { return w == "yes" || w == "on" || w == "true" || w == "1"; }

bool switchOr(const Dict& d, const std::string& key, bool dflt) { return d.find(key) ? isOn(d.word(key)) : dflt; }

GradSpec parseGradScheme(const std::string& w, const std::string& what)
{
    GradSpec g; std::string t = w;
    if (t.rfind("cellLimited ", 0) == 0) {
        g.limited = true; t = t.substr(12);
        if (t.size() < 2 || t.compare(t.size() - 2, 2, " 1") != 0) throw std::runtime_error("unsupported " + what + " scheme '" + w + "' (cellLimited needs limiter coefficient 1)");
        t.resize(t.size() - 2);
    }
    if (t == "Gauss linear") g.base = 0; else if (t == "leastSquares") g.base = 1;
    else throw std::runtime_error("unsupported " + what + " scheme '" + w + "' (supported: Gauss linear, leastSquares, optionally cellLimited <scheme> 1)");
    return g;
}

double parseSnGradLimit(const std::string& w, const std::string& what, bool allowUncorrected)
{
    if (w == "corrected") return -1.0;
    if (w == "uncorrected" && allowUncorrected) return 0.0;
    std::string num;
    if (w.rfind("limited corrected ", 0) == 0) num = w.substr(18);
    else if (w.rfind("limited ", 0) == 0) num = w.substr(8);
    else throw std::runtime_error("unsupported " + what + " scheme '" + w + "' (supported: corrected, " + (allowUncorrected ? "uncorrected, " : "") + "limited corrected X, limited X)");
    size_t used = 0; const double x = std::stod(num, &used);
    if (used != num.size() || !(x >= 0 && x <= 1)) throw std::runtime_error(what + " limit coefficient must be in [0,1]: '" + w + "'");
    return x;
}

SolverCtl parseSolverCtl(const Dict& d)
{
    auto in = [&](const char* k, int def) { return int(d.scalarOr(k, def)); };
    SolverCtl c;
    c.name = d.word("solver");
    c.tol = d.scalarOr("tolerance", 1e-6); c.relTol = d.scalarOr("relTol", 0);
    c.maxIter = in("maxIter", 1000); c.minIter = in("minIter", 0); c.nSweeps = in("nSweeps", 1);
    c.smoother = d.wordOr("smoother", c.smoother);
    c.chebyDegree = in("chebyDegree", 3); c.chebyRatio = d.scalarOr("chebyRatio", 20);
    if (d.find("preconditioner")) {
        const Entry& pe = d.at("preconditioner");
        c.preconditioner = pe.isDict() ? pe.dict->word("preconditioner") : d.word("preconditioner");
    }
    c.nCellsInCoarsestLevel = in("nCellsInCoarsestLevel", 10); c.mergeLevels = in("mergeLevels", 1);
    c.nPreSweeps = in("nPreSweeps", 0); c.nPostSweeps = in("nPostSweeps", 2); c.nFinestSweeps = in("nFinestSweeps", 2);
    c.postSweepsLevelMultiplier = in("postSweepsLevelMultiplier", 1); c.maxPostSweeps = in("maxPostSweeps", 4);
    c.cacheAgglomeration = switchOr(d, "cacheAgglomeration", true); c.interpolateCorrection = switchOr(d, "interpolateCorrection", false);
    c.scaleCorrection = switchOr(d, "scaleCorrection", true); c.directSolveCoarsest = switchOr(d, "directSolveCoarsest", false);
    c.agglomerator = d.wordOr("agglomerator", "faceAreaPair");
    return c;
}

V3 angularVelocity(const V3& axis, double omega)
{
    const double ma = std::sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
    V3 w{};
    for (int i = 0; i < 3; ++i) w[i] = omega * (axis[i] / ma);
    return w;
}

} // namespace gf
