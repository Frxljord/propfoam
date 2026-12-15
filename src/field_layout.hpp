// field_layout.hpp: how volume fields are laid out in case files (cell by cell) and in the solvers (component
// by component), and the patches a case file lists.
#pragma once
#include "foam_io.hpp"
#include "mesh.hpp"

#include <string>
#include <vector>

namespace gf {

// boundary patches of the non-conformal interface; they exist only in memory
inline bool isNccPatch(const std::string& n) { return n.rfind("nccWall", 0) == 0 || n.rfind("nccError", 0) == 0; }

inline std::vector<PatchInfo> fieldPatches(const Mesh& m)
{
    std::vector<PatchInfo> out;
    for (auto& pp : m.patches) if (!isNccPatch(pp.name)) out.push_back(PatchInfo{pp.name, pp.kind == PatchKind::Wall ? "wall" : "patch", pp.size, pp.start});
    if (m.periodic.on) for (const auto* side : {&m.periodic.a, &m.periodic.b}) out.push_back(PatchInfo{side->name, "patch", side->size, 0});
    return out;
}

// values of a cell field on the two periodic patches: those of the cell next to each face (the patches are
// zeroGradient in the case). Appends the values of both patches to pv, in the order fieldPatches lists them.
inline void periodicPatchValues(const Mesh& m, const std::vector<double>& iv, int nc, std::vector<std::vector<double>>& pv)
{
    const Periodic& per = m.periodic;
    if (!per.on) return;
    std::vector<double> va(size_t(per.a.size) * nc), vb(size_t(per.b.size) * nc);
    for (const auto& q : per.pieces) {
        const int own = m.owner[q.face], nei = m.neighbour[q.face], ca = q.aOwner ? own : nei, cb = q.aOwner ? nei : own;
        for (int c = 0; c < nc; ++c) { va[size_t(q.ia) * nc + c] = iv[size_t(ca) * nc + c]; vb[size_t(q.ib) * nc + c] = iv[size_t(cb) * nc + c]; }
    }
    pv.push_back(std::move(va)); pv.push_back(std::move(vb));
}

// per-element nc-tuples (size n*nc) -> component-major (nc*n)
inline std::vector<double> toComponentMajor(const std::vector<double>& v, size_t n, int nc)
{
    std::vector<double> out(size_t(nc) * n);
    for (size_t i = 0; i < n; ++i) for (int c = 0; c < nc; ++c) out[size_t(c) * n + i] = v[i * nc + c];
    return out;
}
// elements [first, first + count) of a component-major array of n elements -> per-element nc-tuples
inline std::vector<double> toTuples(const std::vector<double>& v, size_t n, size_t first, size_t count, int nc)
{
    std::vector<double> out(count * nc);
    for (size_t i = 0; i < count; ++i) for (int c = 0; c < nc; ++c) out[i * nc + c] = v[size_t(c) * n + first + i];
    return out;
}

} // namespace gf
