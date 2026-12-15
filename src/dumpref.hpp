// dumpref.hpp: reader for gfSimpleFoam reference dumps + comparison metrics.
#pragma once
#include "mesh.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace gf {
struct DumpArray { long n = 0; int nc = 1; std::vector<double> v; };  // v: element-major (OpenFOAM layout)
struct DumpDir {
    std::string dir; std::map<std::string, std::pair<long, int>> index;
    bool open(const std::string& d)
    {
        dir = d; index.clear(); std::ifstream f(d + "/index.txt"); if (!f) return false;
        std::string name; long n; int nc; while (f >> name >> n >> nc) index[name] = {n, nc};
        return true;
    }
    bool has(const std::string& n) const { return index.count(n); }
    DumpArray get(const std::string& n) const
    {
        DumpArray a; auto it = index.find(n); if (it == index.end()) return a;
        a.n = it->second.first; a.nc = it->second.second; a.v.resize(size_t(a.n) * a.nc);
        std::ifstream f(dir + "/" + n + ".bin", std::ios::binary); f.read((char*)a.v.data(), std::streamsize(a.v.size() * 8));
        return a;
    }
};
// The first pressure system of a dumped iteration, boundary coefficients folded into diagonal and source.
struct PressureSystem { std::vector<double> diag, source, upper, x0; };
// false: the dump does not match the mesh
inline bool loadPressureSystem(const DumpDir& dump, const Mesh& m, PressureSystem& s)
{
    const std::string eqn = "S.pEqn0";
    s.diag = dump.get(eqn + ".diag").v; s.source = dump.get(eqn + ".source").v;
    s.upper = dump.get(eqn + ".upper").v; s.x0 = dump.get("S.p_bc").v;
    const size_t n = size_t(m.nCells);
    if (s.diag.size() != n || s.source.size() != n || s.x0.size() != n || s.upper.size() != size_t(m.nInternalFaces)) return false;
    for (auto& p : m.patches) {
        const auto ic = dump.get(eqn + ".ic." + p.name).v, bc = dump.get(eqn + ".bc." + p.name).v;
        if (ic.size() != size_t(p.size) || bc.size() != ic.size()) return false;
        for (int j = 0; j < p.size; ++j) { const int c = m.owner[p.start + j]; s.diag[c] += ic[j]; s.source[c] += bc[j]; }
    }
    return true;
}

// comparison of component-major (SoA) data `soa` (nc blocks of n) against element-major reference
struct Cmp { double maxAbs = 0, refMax = 0, rel = 0, maxRelElem = 0; long worst = -1; };
inline Cmp compareSoA(const std::vector<double>& soa, const DumpArray& ref, long n, int nc, double relFloor = 1e-12)
{
    Cmp c;
    for (long i = 0; i < n; ++i) for (int k = 0; k < nc; ++k) c.refMax = std::fmax(c.refMax, std::fabs(ref.v[size_t(i) * nc + k]));
    for (long i = 0; i < n; ++i) for (int k = 0; k < nc; ++k) {
        double r = ref.v[size_t(i) * nc + k], a = soa[size_t(k) * n + i], d = std::fabs(a - r);
        if (!(d <= c.maxAbs) || std::isnan(d)) { c.maxAbs = std::isnan(d) ? INFINITY : std::fmax(c.maxAbs, d); c.worst = i; }
        double e = d / std::fmax(std::fabs(r), relFloor * c.refMax + 1e-300); if (e > c.maxRelElem) c.maxRelElem = e;
    }
    c.rel = c.refMax > 0 ? c.maxAbs / c.refMax : c.maxAbs;
    return c;
}
} // namespace gf
