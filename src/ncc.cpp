// ncc.cpp: see ncc.hpp.
#include "ncc.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unistd.h>

namespace fs = std::filesystem;

namespace gf {

namespace {
inline V3 sub(const V3& a, const V3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
inline V3 add(const V3& a, const V3& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
inline V3 mul(double s, const V3& a) { return {s * a[0], s * a[1], s * a[2]}; }
inline double dot(const V3& a, const V3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline V3 cross(const V3& a, const V3& b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
inline double mag(const V3& a) { return std::sqrt(dot(a, a)); }
inline V3 at(const std::vector<double>& v, int n, int i) { return {v[i], v[n + i], v[2 * n + i]}; }
inline void put(std::vector<double>& v, int n, int i, const V3& x) { v[i] = x[0]; v[n + i] = x[1]; v[2 * n + i] = x[2]; }

// one face as written by gfNccExport
#pragma pack(push, 1)
struct Rec { int32_t cell, nbr; double S[3], C[3], phi, w, dc, ndc, k[3]; };
#pragma pack(pop)

struct Reader {
    std::vector<char> d; size_t p = 0; std::string path;
    explicit Reader(const std::string& f) : path(f)
    {
        std::ifstream in(f, std::ios::binary | std::ios::ate);
        if (!in) throw std::runtime_error("NCC cache: cannot read " + f);
        d.resize(size_t(in.tellg())); in.seekg(0); in.read(d.data(), std::streamsize(d.size()));
    }
    const char* take(size_t n) { if (p + n > d.size()) throw std::runtime_error("NCC cache: truncated " + path); const char* q = d.data() + p; p += n; return q; }
    int i() { int32_t v; std::memcpy(&v, take(4), 4); return v; }
    std::string s() { const int n = i(); return std::string(take(n), n); }
    template<class T> std::vector<T> array(size_t n) { std::vector<T> v(n); if (n) std::memcpy(v.data(), take(n * sizeof(T)), n * sizeof(T)); return v; }
};

std::string stepFile(const std::string& dir, int pos)
{
    char n[32]; std::snprintf(n, sizeof n, "step%05d.bin", pos);
    return dir + "/" + n;
}

void foamHeader(std::ofstream& f, const char* cls, const char* obj)
{
    f << "FoamFile\n{\n    version 2.0;\n    format ascii;\n    class " << cls << ";\n    object " << obj << ";\n}\n";
}

// run a shell command, echoing its output
void runVerbose(const std::string& cmd)
{
    std::fflush(stdout);
    if (std::system(cmd.c_str()) != 0) throw std::runtime_error("command failed: " + cmd);
}
} // namespace

V3 SlidingMesh::rotate(const V3& p, double angle, bool vector) const
{
    const V3 r = vector ? p : sub(p, origin_);
    const double c = std::cos(angle), s = std::sin(angle);
    const V3 q = add(add(mul(c, r), mul(s, cross(axis_, r))), mul((1 - c) * dot(axis_, r), axis_));
    return vector ? q : add(q, origin_);
}

void SlidingMesh::init(const Mesh& base, const V3& origin, const V3& axisOmega)
{
    base_ = base; origin_ = origin;
    const double m = mag(axisOmega);
    if (!(m > 0)) throw std::runtime_error("sliding mesh: zero rotation axis");
    axis_ = mul(1.0 / m, axisOmega);
    const Mesh& b = base_;
    faceRot_.assign(b.nFaces, 0); iface_.clear(); regular_.clear();
    for (int f = 0; f < b.nInternalFaces; ++f) {
        const bool o = b.zoneCell[b.owner[f]], n = b.zoneCell[b.neighbour[f]];
        if (o != n) iface_.push_back(f); else { regular_.push_back(f); faceRot_[f] = o; }
    }
    for (int f = b.nInternalFaces; f < b.nFaces; ++f) faceRot_[f] = b.zoneCell[b.owner[f]];
    if (iface_.empty()) throw std::runtime_error("sliding mesh: the rotating zone has no internal boundary");
}

// The conformal mesh split along the zone boundary: nonCouple1 = stationary side, nonCouple2 = rotating side
// (with its own copy of the points). Cell numbering and the order of all other faces are unchanged.
void SlidingMesh::writeSplitCase(const std::string& dir, double degPerStep, int nSteps) const
{
    const Mesh& b = base_;
    const std::string pm = dir + "/constant/polyMesh/";
    fs::create_directories(pm); fs::create_directories(dir + "/system"); fs::create_directories(dir + "/0");
    std::vector<int> twin(b.nPoints, -1);
    std::vector<int> extra;
    for (int f : iface_) for (int j = b.faceOffsets[f]; j < b.faceOffsets[f + 1]; ++j) {
        const int p = b.faceLabels[j];
        if (twin[p] < 0) { twin[p] = b.nPoints + int(extra.size()); extra.push_back(p); }
    }
    {
        std::ofstream f(pm + "points"); f.precision(17); foamHeader(f, "vectorField", "points");
        f << b.nPoints + int(extra.size()) << "\n(\n";
        auto pt = [&](int p) { f << '(' << b.points[3 * p] << ' ' << b.points[3 * p + 1] << ' ' << b.points[3 * p + 2] << ")\n"; };
        for (int p = 0; p < b.nPoints; ++p) pt(p);
        for (int p : extra) pt(p);
        f << ")\n";
    }
    const int nI = int(regular_.size()), nSide = int(iface_.size()), nBold = b.nBFaces();
    std::ofstream fc(pm + "faces"), ow(pm + "owner"), nb(pm + "neighbour");
    foamHeader(fc, "faceList", "faces"); foamHeader(ow, "labelList", "owner"); foamHeader(nb, "labelList", "neighbour");
    const int nF = nI + nBold + 2 * nSide;
    fc << nF << "\n(\n"; ow << nF << "\n(\n"; nb << nI << "\n(\n";
    // reversed: keep the first point, as face::reverseFace
    auto face = [&](int f, bool rotSide, bool reverse, int owner) {
        const int s = b.faceOffsets[f], n = b.faceOffsets[f + 1] - s;
        fc << n << '(';
        for (int k = 0; k < n; ++k) {
            int p = b.faceLabels[s + (reverse ? (n - k) % n : k)];
            if (rotSide && twin[p] >= 0) p = twin[p];
            fc << (k ? " " : "") << p;
        }
        fc << ")\n"; ow << owner << '\n';
    };
    for (int f : regular_) { face(f, faceRot_[f], false, b.owner[f]); nb << b.neighbour[f] << '\n'; }
    for (int f = b.nInternalFaces; f < b.nFaces; ++f) face(f, faceRot_[f], false, b.owner[f]);
    for (int side = 0; side < 2; ++side) for (int f : iface_) {
        const bool ownRot = b.zoneCell[b.owner[f]];
        const bool takeOwner = side ? ownRot : !ownRot;
        face(f, side == 1, !takeOwner, takeOwner ? b.owner[f] : b.neighbour[f]);
    }
    fc << ")\n"; ow << ")\n"; nb << ")\n";
    {
        std::ofstream f(pm + "boundary"); foamHeader(f, "polyBoundaryMesh", "boundary");
        f << b.patches.size() + 2 << "\n(\n";
        auto patch = [&](const std::string& n, const char* type, int size, int start) { f << n << "\n{\n type " << type << ";\n nFaces " << size << ";\n startFace " << start << ";\n}\n"; };
        for (auto& p : b.patches) patch(p.name, p.kind == PatchKind::Wall ? "wall" : "patch", p.size, nI + p.bstart);
        patch("nonCouple1", "patch", nSide, nI + nBold);
        patch("nonCouple2", "patch", nSide, nI + nBold + nSide);
        f << ")\n";
    }
    {
        std::ofstream f(pm + "cellZones"); foamHeader(f, "regIOobject", "cellZones");
        int n = 0; for (auto z : b.zoneCell) n += z;
        f << "1\n(\nrotatingZone\n{\n type cellZone;\n cellLabels List<label>\n" << n << "\n(\n";
        for (int c = 0; c < b.nCells; ++c) if (b.zoneCell[c]) f << c << '\n';
        f << ");\n}\n)\n";
    }
    // deltaT 1 and omega = one position per step: the exported mesh flux is the volume swept per step
    {
        std::ofstream f(dir + "/system/controlDict"); foamHeader(f, "dictionary", "controlDict");
        f << "application foamRun;\nsolver incompressibleFluid;\nstartFrom startTime;\nstartTime 0;\nstopAt endTime;\nendTime " << nSteps
          << ";\ndeltaT 1;\nwriteControl timeStep;\nwriteInterval " << nSteps + 1 << ";\ntimePrecision 12;\nwritePrecision 17;\n";
    }
    {
        std::ofstream f(dir + "/system/fvSchemes"); foamHeader(f, "dictionary", "fvSchemes");
        f << "ddtSchemes { default Euler; }\ngradSchemes { default Gauss linear; }\ndivSchemes { default none; }\n"
             "laplacianSchemes { default Gauss linear corrected; }\ninterpolationSchemes { default linear; }\nsnGradSchemes { default corrected; }\n";
        std::ofstream g(dir + "/system/fvSolution"); foamHeader(g, "dictionary", "fvSolution");
        g << "solvers {}\nPIMPLE {}\n";
    }
    {
        std::ofstream f(dir + "/constant/dynamicMeshDict"); foamHeader(f, "dictionary", "dynamicMeshDict"); f.precision(17);
        f << "mover\n{\n type motionSolver;\n libs (\"libfvMotionSolvers.so\");\n motionSolver solidBody;\n cellZone rotatingZone;\n"
             " solidBodyMotionFunction rotatingMotion;\n origin (" << origin_[0] << ' ' << origin_[1] << ' ' << origin_[2] << ");\n axis ("
          << axis_[0] << ' ' << axis_[1] << ' ' << axis_[2] << ");\n omega " << degPerStep * std::acos(-1.0) / 180.0 << " [rad/s];\n}\n";
    }
}

void SlidingMesh::preprocess(const std::string& cacheDir, double degPerStep, const std::string& toolsDir, const std::string& buildDir,
                             const std::string& image, bool force)
{
    const double n = 360.0 / degPerStep;
    if (!(degPerStep > 0) || std::fabs(n - std::llround(n)) > 1e-9) throw std::runtime_error("deg/step must divide 360 degrees");
    nPos_ = int(std::llround(n)); degPerStep_ = degPerStep; cache_ = cacheDir;
    symmetric_ = nPos_ % 2 == 0 && !std::getenv("GF_NO_SYMMETRY") && findSymmetry();
    nStored_ = symmetric_ ? nPos_ / 2 : nPos_;

    // identifies the mesh, zone and rotation the cache was made for
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](const void* p, size_t len) { const unsigned char* c = static_cast<const unsigned char*>(p); for (size_t i = 0; i < len; ++i) { h ^= c[i]; h *= 1099511628211ull; } };
    mix(base_.points.data(), base_.points.size() * sizeof(double));
    mix(base_.owner.data(), base_.owner.size() * 4); mix(base_.neighbour.data(), base_.neighbour.size() * 4);
    mix(base_.zoneCell.data(), base_.zoneCell.size());
    std::ostringstream key; key.precision(17);
    key << "format 4\nmesh " << h << "\norigin " << origin_[0] << ' ' << origin_[1] << ' ' << origin_[2] << "\naxis " << axis_[0] << ' ' << axis_[1] << ' ' << axis_[2]
        << "\ndegPerStep " << degPerStep << "\n";

    std::string have;
    { std::ifstream f(cacheDir + "/key.txt"); std::stringstream s; s << f.rdbuf(); have = s.str(); }
    std::printf("NCC preprocessing: %d positions of %g deg (rotatingZone interface: %zu faces per side)\n", nPos_, degPerStep, iface_.size());
    if (symmetric_) std::printf("NCC preprocessing: the rotating zone is 180-degree symmetric, only %d positions (half a turn) are needed\n", nStored_);
    if (!force && have == key.str() && fs::exists(stepFile(cacheDir, nStored_))) {
        std::printf("NCC preprocessing: cache %s matches this mesh and rotation, reusing it\n", cacheDir.c_str());
        loadSwept(); return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    fs::remove_all(cacheDir); fs::create_directories(cacheDir);
    const std::string work = fs::absolute(cacheDir + "/ofcase").string();
    const std::string ofbin = fs::absolute(buildDir + "/of13").string();
    const std::string tool = fs::absolute(toolsDir + "/gfNccExport").string();
    const std::string user = std::to_string(getuid()) + ":" + std::to_string(getgid());
    const std::string docker = "docker run --rm --user " + user + " --entrypoint bash ";

    const fs::path exe = ofbin + "/gfNccExport";
    if (!fs::exists(exe) || fs::last_write_time(exe) < fs::last_write_time(tool + "/gfNccExport.C")) {
        std::printf("NCC preprocessing [1/4]: compiling the exporter with OpenFOAM-13 (%s)\n", image.c_str());
        fs::create_directories(ofbin);
        runVerbose(docker + "-v '" + tool + "':/src:ro -v '" + ofbin + "':/out " + image +
                   " -c 'source /opt/openfoam13/etc/bashrc; cp -r /src /tmp/b && cd /tmp/b && GF_BIN=/out wmake > /out/wmake.log 2>&1 || { cat /out/wmake.log; exit 1; }'");
    } else std::printf("NCC preprocessing [1/4]: exporter already built\n");

    std::printf("NCC preprocessing [2/4]: writing the mesh split along the zone boundary\n");
    writeSplitCase(work, degPerStep, nStored_);
    std::printf("NCC preprocessing [2/4]: done (%.1f s)\n", elapsed());

    std::printf("NCC preprocessing [3/4]: createNonConformalCouples (OpenFOAM-13)\n");
    const std::string of = docker + "-v '" + work + "':/case -v '" + ofbin + "':/gfbin:ro -w /case " + image + " -c 'source /opt/openfoam13/etc/bashrc; set -o pipefail; ";
    runVerbose(of + "createNonConformalCouples -overwrite nonCouple1 nonCouple2 > log.createNonConformalCouples 2>&1 || { tail -40 log.createNonConformalCouples; exit 1; }'");
    std::printf("NCC preprocessing [3/4]: done (%.1f s)\n", elapsed());

    std::printf("NCC preprocessing [4/4]: rotating through %d positions (OpenFOAM-13 mesh motion and NCC stitching)\n", nStored_);
    runVerbose(of + "/gfbin/gfNccExport -nSteps " + std::to_string(nStored_) + " -out export 2>&1 | tee log.gfNccExport | grep --line-buffered -E \"^gfNccExport|FATAL\" || { tail -40 log.gfNccExport; exit 1; }'");
    for (auto& e : fs::directory_iterator(work + "/export")) fs::rename(e.path(), fs::path(cacheDir) / e.path().filename());
    fs::copy_file(work + "/log.gfNccExport", cacheDir + "/log.gfNccExport", fs::copy_options::overwrite_existing);
    if (!std::getenv("GF_NCC_KEEP")) fs::remove_all(work);       // keep: the split OpenFOAM-13 case, for comparisons
    if (!fs::exists(stepFile(cacheDir, nStored_))) throw std::runtime_error("NCC preprocessing: export incomplete");
    std::ofstream(cacheDir + "/key.txt") << key.str();
    double bytes = 0; for (auto& e : fs::directory_iterator(cacheDir)) if (e.is_regular_file()) bytes += double(e.file_size());
    std::printf("NCC preprocessing: finished in %.1f s, cache %s (%.2f GB)\n", elapsed(), cacheDir.c_str(), bytes / 1e9);
    loadSwept();
}

void SlidingMesh::loadSwept()
{
    Reader r(cache_ + "/meshPhiInternal.bin");
    const int n = r.i();
    if (n != int(regular_.size())) throw std::runtime_error("NCC cache: internal face count differs from this mesh");
    sweptInternal_ = r.array<double>(n);
    sweptBoundary_.assign(base_.nBFaces(), 0.0);
    const int np = r.i();
    for (int i = 0; i < np; ++i) {
        const std::string name = r.s(); const int size = r.i(); const auto v = r.array<double>(size);
        const int id = base_.patchID(name);
        if (id < 0) { if (size) throw std::runtime_error("NCC cache: unknown patch " + name); continue; }
        if (size != base_.patches[id].size) throw std::runtime_error("NCC cache: patch size differs: " + name);
        std::copy(v.begin(), v.end(), sweptBoundary_.begin() + base_.patches[id].bstart);
    }
}

// 180-degree symmetry of the rotating zone: each rotor cell and face has an image under the half turn
bool SlidingMesh::findSymmetry()
{
    const Mesh& b = base_;
    const int nC = b.nCells, nF = b.nFaces;
    const double tol = 1e-8, pi = std::acos(-1.0);
    auto cellKey = [](long long x, long long y, long long z) { return uint64_t(x) * 73856093ull ^ uint64_t(y) * 19349663ull ^ uint64_t(z) * 83492791ull; };
    // match each item of `items` to the item whose point is the half-turn image of its own point
    auto match = [&](const std::vector<int>& items, const std::vector<double>& xyz, int stride, std::vector<int>& perm) {
        std::unordered_multimap<uint64_t, int> grid; grid.reserve(items.size() * 2);
        const double h = 1e-6;
        auto q = [&](double v) { return (long long)std::floor(v / h); };
        for (int i : items) { const V3 p = at(xyz, stride, i); grid.insert({cellKey(q(p[0]), q(p[1]), q(p[2])), i}); }
        for (int i : items) {
            const V3 p = rotate(at(xyz, stride, i), pi, false);
            int found = -1;
            for (int dx = -1; dx <= 1 && found < 0; ++dx) for (int dy = -1; dy <= 1 && found < 0; ++dy) for (int dz = -1; dz <= 1 && found < 0; ++dz) {
                auto r = grid.equal_range(cellKey(q(p[0]) + dx, q(p[1]) + dy, q(p[2]) + dz));
                for (auto it = r.first; it != r.second; ++it) if (mag(sub(at(xyz, stride, it->second), p)) < tol) { found = it->second; break; }
            }
            if (found < 0) return false;
            perm[i] = found;
        }
        for (int i : items) if (perm[perm[i]] != i) return false;
        return true;
    };
    cellPerm_.resize(nC); facePerm_.resize(nF);
    for (int c = 0; c < nC; ++c) cellPerm_[c] = c;
    for (int f = 0; f < nF; ++f) facePerm_[f] = f;
    std::vector<int> cells, faces;
    for (int c = 0; c < nC; ++c) if (b.zoneCell[c]) cells.push_back(c);
    for (int f = 0; f < nF; ++f) if (faceRot_[f]) faces.push_back(f);
    if (!match(cells, b.C, nC, cellPerm_) || !match(faces, b.Cf, nF, facePerm_)) return false;
    for (int c : cells) if (std::fabs(b.V[c] - b.V[cellPerm_[c]]) > 1e-6 * b.V[c]) return false;
    for (int f : faces) {
        const int g = facePerm_[f];
        if ((f < b.nInternalFaces) != (g < b.nInternalFaces)) return false;
        if (f >= b.nInternalFaces) { if (b.bfacePatch[f - b.nInternalFaces] != b.bfacePatch[g - b.nInternalFaces] || cellPerm_[b.owner[f]] != b.owner[g]) return false; }
        else {
            const int o = cellPerm_[b.owner[f]], n = cellPerm_[b.neighbour[f]];
            if (!((o == b.owner[g] && n == b.neighbour[g]) || (n == b.owner[g] && o == b.neighbour[g]))) return false;
        }
    }
    return true;
}

double SlidingMesh::angleOfFile(int file) const { return (file % nPos_) * degPerStep_ * std::acos(-1.0) / 180.0; }

double SlidingMesh::interfaceArea() const
{
    double a = 0; for (int f : iface_) a += base_.magSf[f];
    return a;
}

NccPosition SlidingMesh::load(int file) const
{
    const Mesh& b = base_;
    const int nReg = int(regular_.size()), nBold = b.nBFaces(), nSide = int(iface_.size());
    if (mover_) return computePosition(file);
    Reader r(stepFile(cache_, file));
    std::map<std::string, std::vector<Rec>> wall, error; std::vector<Rec> coupled;
    const int np = r.i();
    for (int i = 0; i < np; ++i) {
        const std::string name = r.s(), type = r.s(); const int n = r.i();
        std::vector<Rec> v = r.array<Rec>(n);
        if (type == "coupled") coupled.insert(coupled.end(), v.begin(), v.end());
        else if (type == "orig") wall[name] = std::move(v);
        else if (!v.empty()) error[name] = std::move(v);
    }
    const int nChanged = r.i();
    const std::vector<Rec> changed = r.array<Rec>(nChanged);      // cell = face index in the split mesh

    auto geo = [](const Rec& x, bool flip) {                      // flip: seen from the other cell
        const double s = flip ? -1.0 : 1.0;
        return FaceGeo{{s * x.S[0], s * x.S[1], s * x.S[2]}, {x.C[0], x.C[1], x.C[2]}, s * x.phi, flip ? 1.0 - x.w : x.w, x.dc, x.ndc,
                       {s * x.k[0], s * x.k[1], s * x.k[2]}};
    };
    NccPosition p;
    int k = 0, nWall = 0;
    auto addB = [&](const std::vector<Rec>& v) { for (auto& x : v) { p.bCell.push_back(x.cell); p.bGeo.push_back(geo(x, false)); } };
    for (auto& [name, v] : wall) { p.bGroups.push_back({"nccWall" + std::to_string(++k), int(v.size())}); addB(v); nWall += int(v.size()); }
    if (k != 2 || nWall != 2 * nSide) throw std::runtime_error("NCC cache: interface patches do not match this mesh");
    k = 0;
    for (auto& [name, v] : error) { p.bGroups.push_back({"nccError" + std::to_string(++k), int(v.size())}); addB(v); }

    // coupled faces in upper-triangular order (owner, neighbour); they may repeat a cell pair
    const int nCp = int(coupled.size());
    std::vector<std::pair<uint64_t, int>> order(nCp);
    auto key = [](int o, int n) { return (uint64_t(uint32_t(o)) << 32) | uint32_t(n); };
    for (int i = 0; i < nCp; ++i) order[i] = {key(std::min(coupled[i].cell, coupled[i].nbr), std::max(coupled[i].cell, coupled[i].nbr)), i};
    std::stable_sort(order.begin(), order.end(), [](auto& a, auto& c) { return a.first < c.first; });
    std::vector<int> before(nCp);                 // regular faces preceding each coupled face (equal cell pairs: regular first)
    for (int i = 0; i < nCp; ++i) {
        before[i] = int(std::upper_bound(regular_.begin(), regular_.end(), order[i].first,
                        [&](uint64_t v, int f) { return v < key(b.owner[f], b.neighbour[f]); }) - regular_.begin());
        const Rec& x = coupled[order[i].second];
        const int own = std::min(x.cell, x.nbr), nei = std::max(x.cell, x.nbr);
        p.cSlot.push_back(before[i] + i); p.cOwn.push_back(own); p.cNei.push_back(nei);
        p.cGeo.push_back(geo(x, x.cell != own));
    }
    const int nI = nReg + nCp;
    for (const Rec& x : changed) {
        if (x.cell < 0 || x.cell >= nReg + nBold) throw std::runtime_error("NCC cache: corrected face index out of range");
        const int slot = x.cell < nReg ? x.cell + int(std::upper_bound(before.begin(), before.end(), x.cell) - before.begin()) : nI + x.cell - nReg;
        p.corrSlot.push_back(slot); p.corrGeo.push_back(geo(x, false));
    }
    return p;
}

void SlidingMesh::setPosition(long step, Mesh& out)
{
    const auto t0 = std::chrono::steady_clock::now();
    const Mesh& b = base_;
    const int nC = b.nCells, nSide = int(iface_.size()), nBold = b.nBFaces();
    const int file = fileOf(step);
    const double angle = angleOfFile(file);
    const NccPosition P = load(file);
    const int nCp = int(P.cSlot.size());

    // internal faces: regular faces in order, coupled faces at their slots
    struct IF { int own, nei, base, couple; };
    std::vector<IF> faces(regular_.size() + nCp);
    for (int s = 0, k = 0, i = 0; s < int(faces.size()); ++s) {
        if (k < nCp && P.cSlot[k] == s) { faces[s] = {P.cOwn[k], P.cNei[k], -1, k}; ++k; }
        else { faces[s] = {b.owner[regular_[i]], b.neighbour[regular_[i]], i, -1}; ++i; }
    }
    const std::vector<std::pair<std::string, int>>& bgroups = P.bGroups;
    const std::vector<int>& bfaces = P.bCell;

    const int nI = int(faces.size()), nB = nBold + int(bfaces.size()), nF = nI + nB;
    out.nCells = nC; out.nInternalFaces = nI; out.nFaces = nF; out.nPoints = b.nPoints;
    out.points = b.points;
    out.faceOffsets.clear(); out.faceLabels.clear();      // coupled faces have no point list
    out.owner.assign(nF, 0); out.neighbour.assign(nI, 0);
    out.Cf.assign(3 * size_t(nF), 0); out.Sf.assign(3 * size_t(nF), 0); out.magSf.assign(nF, 0);
    out.weights.assign(nF, 1.0); out.deltaCoeffs.assign(nF, 0); out.nonOrthDeltaCoeffs.assign(nF, 0); out.corrVec.assign(3 * size_t(nF), 0);
    baseFace_.assign(nF, -1); sweptNow_.assign(nF, 0.0);
    out.V = b.V; out.C = b.C; out.zoneCell = b.zoneCell;
    for (int c = 0; c < nC; ++c) if (b.zoneCell[c]) put(out.C, nC, c, rotate(at(b.C, nC, c), angle, false));

    // faces of the base mesh: rigid rotation, scalar interpolation geometry unchanged
    auto copyFace = [&](int to, int f) {
        V3 S = at(b.Sf, b.nFaces, f), Cf = at(b.Cf, b.nFaces, f), cv = at(b.corrVec, b.nFaces, f);
        if (faceRot_[f]) { S = rotate(S, angle, true); Cf = rotate(Cf, angle, false); cv = rotate(cv, angle, true); }
        put(out.Sf, nF, to, S); put(out.Cf, nF, to, Cf); put(out.corrVec, nF, to, cv);
        out.magSf[to] = b.magSf[f]; out.weights[to] = b.weights[f];
        out.deltaCoeffs[to] = b.deltaCoeffs[f]; out.nonOrthDeltaCoeffs[to] = b.nonOrthDeltaCoeffs[f];
        baseFace_[to] = f;
    };
    // faces from OpenFOAM-13
    auto ofFace = [&](int to, const FaceGeo& x) {
        const V3 S{x.S[0], x.S[1], x.S[2]};
        put(out.Sf, nF, to, S); put(out.Cf, nF, to, {x.C[0], x.C[1], x.C[2]});
        put(out.corrVec, nF, to, {x.k[0], x.k[1], x.k[2]});
        out.magSf[to] = mag(S); out.weights[to] = x.w;
        out.deltaCoeffs[to] = x.dc; out.nonOrthDeltaCoeffs[to] = x.ndc;
        sweptNow_[to] = x.swept;
    };
    for (int i = 0; i < nI; ++i) {
        out.owner[i] = faces[i].own; out.neighbour[i] = faces[i].nei;
        if (faces[i].base >= 0) { copyFace(i, regular_[faces[i].base]); sweptNow_[i] = sweptInternal_[faces[i].base]; }
        else ofFace(i, P.cGeo[faces[i].couple]);
    }
    for (int j = 0; j < nBold; ++j) {
        out.owner[nI + j] = b.owner[b.nInternalFaces + j]; copyFace(nI + j, b.nInternalFaces + j); sweptNow_[nI + j] = sweptBoundary_[j];
    }
    for (int j = 0; j < int(bfaces.size()); ++j) { out.owner[nI + nBold + j] = bfaces[j]; ofFace(nI + nBold + j, P.bGeo[j]); }

    // faces next to the interface whose geometry OpenFOAM-13 corrected to keep the cells closed
    for (size_t j = 0; j < P.corrSlot.size(); ++j) ofFace(P.corrSlot[j], P.corrGeo[j]);

    out.patches = b.patches;
    for (auto& p : out.patches) p.start = nI + p.bstart;
    out.bfacePatch = b.bfacePatch;
    int bstart = nBold;
    for (auto& [name, size] : bgroups) {
        Patch p; p.name = name; p.kind = PatchKind::Patch; p.bstart = bstart; p.start = nI + bstart; p.size = size;
        out.bfacePatch.resize(bstart + size, int(out.patches.size()));
        out.patches.push_back(p); bstart += size;
    }
    out.buildAddressing();

    out.mrfFace.assign(nF, 0);
    for (int f = 0; f < nI; ++f) if (out.zoneCell[out.owner[f]] || out.zoneCell[out.neighbour[f]]) out.mrfFace[f] = 1;
    for (int f = nI; f < nI + nBold; ++f) if (out.zoneCell[out.owner[f]]) out.mrfFace[f] = 1;
    // wall distance: that of the unrotated mesh (exact in the zone; stationary cells next to an
    // axisymmetric interface change very little)
    out.y = b.y; out.yB = b.yB; out.nearWallY = b.nearWallY; out.hFace = b.hFace; out.wallSpan = b.wallSpan;
    out.yB.resize(nB, 0.0); out.nearWallY.resize(nB, 0.0);
    for (int j = nBold; j < nB; ++j) out.yB[j] = b.y[out.owner[nI + j]];

    double side = 0, open = 0;
    for (int f : iface_) side += b.magSf[f];
    for (int j = 0; j < nSide; ++j) open += out.magSf[nI + nBold + j];
    stats.nCouples = nCp; stats.sideArea = side; stats.uncovered = open / side;
    stats.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

std::vector<double> SlidingMesh::meshFlux(double dt) const
{
    std::vector<double> phi(sweptNow_.size());
    for (size_t i = 0; i < phi.size(); ++i) phi[i] = sweptNow_[i] / dt;
    return phi;
}

} // namespace gf
