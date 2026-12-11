// dumpref.hpp: reader for gfSimpleFoam reference dumps + comparison metrics.
#pragma once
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
