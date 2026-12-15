#include "acoustics.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iomanip>
#include <sstream>

namespace gf {

namespace {

constexpr int STEADY_BLOCK = 256;   // frames per GPU launch when synthesising the steady rotation

struct Clock {
    double& total;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    ~Clock() { total += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); }
};

void require(int status) {
    if (status) throw std::runtime_error(std::string("acoustics: ") + f1a_last_error());
}

const char* modeName(Acoustics::Mode m) {
    switch (m) {
    case Acoustics::Mode::MovingMesh: return "moving mesh";
    case Acoustics::Mode::SteadyMRF: return "steady MRF";
    case Acoustics::Mode::TransientMRF: return "transient MRF";
    default: return "static surface";
    }
}

template <class T> void put(std::ofstream& f, const std::vector<T>& v) {
    f.write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * sizeof(T)));
}

} // namespace

Acoustics::Acoustics(Simple& s, const AcousticOptions& o, long totalSteps, const std::string& outDir)
    : S(s), opt(o), out(outDir)
{
    Clock clock{seconds};
    const CaseConfig& cfg = S.cfg;
    if (!(opt.frequency > 0)) throw std::runtime_error("acoustics: --acoustic-freq must be positive");
    if (opt.observers.empty()) throw std::runtime_error("acoustics: give at least one --observer X Y Z");
    if (!(opt.soundSpeed > 0)) throw std::runtime_error("acoustics: sound speed must be positive");
    if (opt.patches.empty()) opt.patches = S.forcePatchNames;
    omegaMag = mag(cfg.Omega);

    // acoustic faces; each must rotate (cell in the rotating zone) or all must stand still
    std::vector<int> ids;
    int rotating = 0;
    for (const auto& name : opt.patches) {
        const int pid = S.hm.patchID(name);
        if (pid < 0) throw std::runtime_error("acoustics: patch not found: " + name);
        const Patch& pp = S.hm.patches[pid];
        if (pp.kind != PatchKind::Wall) throw std::runtime_error("acoustics: patch is not a wall: " + name);
        for (int i = 0; i < pp.size; ++i) {
            ids.push_back(pp.bstart + i);
            const int cell = S.hm.owner[S.hm.nInternalFaces + pp.bstart + i];
            rotating += (cfg.moving || cfg.mrf) && omegaMag > 0 && !S.hm.zoneCell.empty() && S.hm.zoneCell[cell];
        }
    }
    faces = int(ids.size());
    if (!faces) throw std::runtime_error("acoustics: the selected patches have no faces");
    const bool mixed = rotating && rotating != faces;
    if (S.hm.periodic.on) {   // the other half of the surface: the same faces, turned by 180 degrees
        imageFrom = faces;
        ids.insert(ids.end(), ids.begin(), ids.begin() + imageFrom);
        faces *= 2;
    }
    if (mixed)
        throw std::runtime_error("acoustics: the selected patches mix rotating and stationary faces");
    if (rotating) mode = cfg.moving ? Mode::MovingMesh : cfg.transient ? Mode::TransientMRF : Mode::SteadyMRF;
    else if (cfg.transient) mode = Mode::Static;
    else throw std::runtime_error("acoustics: a steady case radiates only through MRF rotation of the patch");

    bface.upload(ids);
    if (cfg.moving && !cfg.bfacePerm.empty()) bperm.upload(cfg.bfacePerm);
    bad.alloc(1);

    captureStart();

    std::filesystem::create_directories(out);
    if (mode != Mode::SteadyMRF) {
        const double dt = cfg.deltaT;
        stride = int(std::max(1LL, std::llround(1.0 / (opt.frequency * dt))));
        planned = totalSteps / stride;
        if (planned < 2) throw std::runtime_error("acoustics: the run is shorter than two acoustic periods");
        std::vector<double> t;
        t.reserve(planned);
        double now = S.time;
        for (long i = 1; i <= totalSteps; ++i) {   // the same accumulation as Simple::time
            now += dt;
            if (i % stride == 0) t.push_back(now);
        }
        create(t);
        std::printf("acoustics (%s): %d faces, %zu observers; requested %g Hz -> every %d steps = %g Hz, %ld samples\n",
                    modeName(mode), faces, opt.observers.size(), opt.frequency, stride, 1.0 / (stride * dt), planned);
    } else {
        std::printf("acoustics (steady MRF): %d faces, %zu observers; %g Hz, %g revolutions, after the flow solve\n",
                    faces, opt.observers.size(), opt.frequency, opt.revolutions);
    }
}

Acoustics::~Acoustics() { f1a_destroy(f1a); }

// Geometry at the start; normals point out of the body (OpenFOAM's boundary Sf points into it).
void Acoustics::captureStart()
{
    center0.alloc(3 * size_t(faces)); normal0.alloc(3 * size_t(faces)); area0.alloc(faces);
    const bool swapped = S.cfg.moving && bperm.n && S.sliding->relabelled(S.position);
    DM m = S.m;
    const int *id = bface, *perm = swapped ? bperm.p : nullptr;
    double *c = center0, *n = normal0, *a = area0;
    const long image = imageFrom ? imageFrom : faces;
    forEach(faces, [=] __device__(long i) {
        const int j = perm ? perm[id[i]] : id[i], f = m.nI + j;
        a[i] = m.magSf[f];
        for (int d = 0; d < 3; ++d) {
            const bool turned = i >= image;
            c[3 * i + d] = turned ? m.rx[d] + m.rs[d] * m.cfc(d, f) : m.cfc(d, f);
            n[3 * i + d] = -(turned ? m.rs[d] : 1.0) * m.sf(d, f) / m.magSf[f];
        }
    });
    CK(cudaStreamSynchronize(curStream()));
}

// Allocate the F1A accumulator for source times t.
void Acoustics::create(const std::vector<double>& t)
{
    const CaseConfig& cfg = S.cfg;
    times = t;
    const int n = int(t.size());
    // As the reference: solver deltaT inferred from the times; observer times offset by 1e-6 deltaT
    std::vector<double> query(n);
    for (int i = 0; i < n; ++i) query[i] = t[i] + (i ? t[i] - t[i - 1] : t[1] - t[0]) * 1.0e-6;

    F1AConfig c{};
    c.moving = mode != Mode::Static;
    c.rigid_rotation = mode == Mode::SteadyMRF || mode == Mode::TransientMRF;
    c.adjust_time_step = !opt.bdf2;
    c.faces = faces;
    c.observers = int(opt.observers.size());
    c.times = n;
    c.block_capacity = mode == Mode::SteadyMRF ? std::min(n, STEADY_BLOCK) : 1;
    // The GPU holds only the observer samples still in flight: those the largest delay reaches ahead,
    // plus the ones collected between two flushes.
    interval = mode == Mode::SteadyMRF ? c.block_capacity : (opt.writeEvery > 0 ? opt.writeEvery : 50);
    const double ahead = std::ceil(farthest() / opt.soundSpeed / (t[1] - t[0]));
    c.window = int(std::min(double(n), ahead + interval + c.block_capacity + 4));
    window = c.window;
    c.density = cfg.rhoInf;
    c.sound_speed = opt.soundSpeed;
    for (int d = 0; d < 3; ++d) { c.omega[d] = cfg.Omega[d]; c.rotation_center[d] = cfg.origin[d]; }
    c.rotation_reference_time = mode == Mode::SteadyMRF ? 0.0 : S.time;
    if (mode == Mode::Static) {
        const double spacing = t[1] - t[0];
        double scale = 1;
        for (double v : t) scale = std::max(scale, std::fabs(v));
        bool uniform = true;
        for (int i = 1; i < n; ++i)
            uniform &= std::fabs((t[i] - t[i - 1]) - spacing) <= 64 * 2.220446049250313e-16 * scale;
        c.uniform = uniform;
        c.uniform_spacing = spacing;
        c.uniform_epsilon = spacing * 1.0e-6;
    }
    std::vector<double> obs;
    for (const auto& x : opt.observers) obs.insert(obs.end(), x.begin(), x.end());
    const auto hc = center0.download(), hn = normal0.download(), ha = area0.download();
    f1a = f1a_create(&c, hc.data(), hn.data(), ha.data(), t.data(), query.data(), obs.data());
    if (!f1a) require(1);

    sum1.assign(3 * opt.observers.size(), 0.0); sum2 = sum1; rows = 0;
    vtk = opt.vtk > 0 || (opt.vtk < 0 && mode == Mode::SteadyMRF);
    if (vtk) std::filesystem::create_directories(out + "/acoustics_paraview");
    csv.open(out + "/acoustics.csv");
    csv.precision(17);
    csv << "time_s";
    for (size_t o = 0; o < opt.observers.size(); ++o)
        csv << ",p_thickness_" << o << ",p_loading_" << o << ",p_total_" << o;
    csv << std::endl;
    if (!csv) throw std::runtime_error("acoustics: cannot write " + out + "/acoustics.csv");
    std::printf("acoustics: GPU observer window %d of %d samples (largest delay %.4g s)\n", window, n,
                farthest() / opt.soundSpeed);

    pressure.alloc(size_t(c.block_capacity) * faces);
    if (mode == Mode::MovingMesh) {
        center.alloc(3 * size_t(faces)); normal.alloc(3 * size_t(faces)); area.alloc(faces);
        velocity.alloc(3 * size_t(faces)); acceleration.alloc(3 * size_t(faces));
    }
    if (opt.dump) {
        const std::string dir = out + "/acoustic_surface";
        std::filesystem::create_directories(dir);
        std::ofstream meta(dir + "/meta.txt");
        meta.precision(17);
        meta << "mode " << modeName(mode) << "\nfaces " << faces << "\nrho " << cfg.rhoInf << "\nsound_speed " << opt.soundSpeed
             << "\nbdf2 " << int(opt.bdf2) << "\nomega " << cfg.Omega[0] << ' ' << cfg.Omega[1] << ' ' << cfg.Omega[2]
             << "\ncenter " << cfg.origin[0] << ' ' << cfg.origin[1] << ' ' << cfg.origin[2]
             << "\nreference_time " << c.rotation_reference_time << "\n";
        for (const auto& x : opt.observers) meta << "observer " << x[0] << ' ' << x[1] << ' ' << x[2] << "\n";
        std::ofstream ref(dir + "/reference.bin", std::ios::binary), tm(dir + "/times.bin", std::ios::binary);
        put(ref, hc); put(ref, hn); put(ref, ha); put(tm, t);
        dumpP.open(dir + "/pressure.bin", std::ios::binary);
        if (mode == Mode::MovingMesh) dumpG.open(dir + "/geometry.bin", std::ios::binary);
    }
}

// Surface pressure [Pa] and, on a moving mesh, the current source geometry and kinematics.
void Acoustics::gather(double elapsed)
{
    const CaseConfig& cfg = S.cfg;
    const bool moving = mode == Mode::MovingMesh;
    const bool swapped = moving && bperm.n && S.sliding->relabelled(S.position);
    DM m = S.m;
    const int *id = bface, *perm = swapped ? bperm.p : nullptr;
    const double* pb = S.p.b;
    const double rho = cfg.rhoInf;
    double* p = pressure;
    if (!moving) {
        forEach(faces, [=] __device__(long i) { p[i] = pb[id[i]] * rho; });
    } else {
        bad.zero();
        double *c = center, *n = normal, *a = area, *v = velocity, *acc = acceleration;
        const double* c0 = center0;
        int* flag = bad;
        const double w0 = cfg.Omega[0], w1 = cfg.Omega[1], w2 = cfg.Omega[2];
        const double x0 = cfg.origin[0], x1 = cfg.origin[1], x2 = cfg.origin[2];
        const double a0 = w0 / omegaMag, a1 = w1 / omegaMag, a2 = w2 / omegaMag;
        const double cs = std::cos(omegaMag * elapsed), sn = std::sin(omegaMag * elapsed);
        forEach(faces, [=] __device__(long i) {
            // slot of the same physical face (the rotor is renumbered every half turn)
            const int j = perm ? perm[id[i]] : id[i], f = m.nI + j;
            p[i] = pb[j] * rho;
            a[i] = m.magSf[f];
            for (int d = 0; d < 3; ++d) { c[3 * i + d] = m.cfc(d, f); n[3 * i + d] = -m.sf(d, f) / m.magSf[f]; }
            const double r0 = c[3 * i] - x0, r1 = c[3 * i + 1] - x1, r2 = c[3 * i + 2] - x2;
            const double u0 = w1 * r2 - w2 * r1, u1 = w2 * r0 - w0 * r2, u2 = w0 * r1 - w1 * r0;
            v[3 * i] = u0; v[3 * i + 1] = u1; v[3 * i + 2] = u2;
            acc[3 * i] = w1 * u2 - w2 * u1; acc[3 * i + 1] = w2 * u0 - w0 * u2; acc[3 * i + 2] = w0 * u1 - w1 * u0;
            // a face index must follow one physical face: compare with its rotated start position
            const double s0 = c0[3 * i] - x0, s1 = c0[3 * i + 1] - x1, s2 = c0[3 * i + 2] - x2;
            const double as = a0 * s0 + a1 * s1 + a2 * s2;
            const double e0 = cs * s0 + sn * (a1 * s2 - a2 * s1) + (1 - cs) * as * a0 - r0;
            const double e1 = cs * s1 + sn * (a2 * s0 - a0 * s2) + (1 - cs) * as * a1 - r1;
            const double e2 = cs * s2 + sn * (a0 * s1 - a1 * s0) + (1 - cs) * as * a2 - r2;
            if (e0 * e0 + e1 * e1 + e2 * e2 > 1e-2 * a[i]) atomicAdd(flag, 1);
        });
    }
    CK(cudaStreamSynchronize(curStream()));
    if (moving && bad.download()[0])
        throw std::runtime_error("acoustics: blade faces are not where rigid rotation puts them (face mapping lost)");
}

void Acoustics::push(int count)
{
    const bool moving = mode == Mode::MovingMesh;
    require(f1a_push(f1a, count, pressure.p, nullptr, moving ? center.p : nullptr, moving ? normal.p : nullptr,
                     moving ? area.p : nullptr, moving ? velocity.p : nullptr, moving ? acceleration.p : nullptr));
    samples += count;
    if (dumpP.is_open()) {
        auto h = pressure.download();
        h.resize(size_t(count) * faces);
        put(dumpP, h);
    }
    if (dumpG.is_open())
        for (auto* a : {&center, &normal, &area, &velocity, &acceleration}) put(dumpG, a->download());
}

void Acoustics::step()
{
    ++steps;
    if (mode == Mode::SteadyMRF || steps % stride != 0 || samples >= planned) return;
    Clock clock{seconds};
    gather(times[samples] - (times[0] - stride * S.cfg.deltaT));
    push(1);
    if (samples % interval == 0) {
        flush(samples - 1);   // the newest observer sample can still receive sound
        if (dumpP.is_open()) dumpP.flush();
        if (dumpG.is_open()) dumpG.flush();
    }
}

void Acoustics::finish()
{
    Clock clock{seconds};
    if (mode != Mode::SteadyMRF) {
        if (samples) flush(samples);
        std::printf("acoustics: %d samples written to %s/acoustics.csv\n", samples, out.c_str());
        writeLevels();
        return;
    }
    // Sources from t = 0; the record starts once sound from every face has reached every observer.
    const double dt = 1.0 / opt.frequency;
    const double period = 2 * PI / omegaMag;
    const long first = long(std::ceil(farthest() / opt.soundSpeed / dt)) + 2;
    const long window = std::max(2L, std::lround(opt.revolutions * period / dt));
    if (first + window > 50'000'000) throw std::runtime_error("acoustics: too many samples; lower the frequency");
    std::vector<double> t(first + window);
    for (size_t i = 0; i < t.size(); ++i) t[i] = double(i) * dt;
    firstRow = int(first);
    create(t);
    const int block = int(pressure.n / faces);
    gather(0);
    for (int k = 1; k < block; ++k)
        CK(cudaMemcpy(pressure.p + size_t(k) * faces, pressure.p, faces * sizeof(double), cudaMemcpyDeviceToDevice));
    while (samples < int(t.size())) {
        push(std::min(block, int(t.size()) - samples));
        flush(samples < int(t.size()) ? samples - 1 : samples);
    }
    std::printf("acoustics: %g samples per revolution; observer times %g to %g s written to %s/acoustics.csv\n",
                period / dt, t[first], t.back(), out.c_str());
    writeLevels();
}

namespace {
// ASCII VTK PolyData with one vertex per observer. `row` holds 3 interleaved components per observer; `fields` picks them.
void writePoints(const std::string& path, const std::vector<std::array<double, 3>>& obs,
                 const std::vector<std::pair<const char*, int>>& fields, const std::vector<double>* row,
                 const std::vector<std::pair<std::string, std::vector<double>>>* extra = nullptr)
{
    const size_t n = obs.size();
    std::ofstream f(path);
    f << std::setprecision(7);
    f << "<?xml version=\"1.0\"?><VTKFile type=\"PolyData\" version=\"0.1\"><PolyData><Piece NumberOfPoints=\"" << n
      << "\" NumberOfVerts=\"" << n << "\" NumberOfPolys=\"0\"><Points><DataArray type=\"Float32\" NumberOfComponents=\"3\" format=\"ascii\">";
    for (const auto& x : obs) f << x[0] << ' ' << x[1] << ' ' << x[2] << ' ';
    f << "</DataArray></Points><Verts><DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">";
    for (size_t i = 0; i < n; ++i) f << i << ' ';
    f << "</DataArray><DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">";
    for (size_t i = 0; i < n; ++i) f << i + 1 << ' ';
    f << "</DataArray></Verts><PointData>";
    if (row)
        for (const auto& [name, c] : fields) {
            f << "<DataArray type=\"Float32\" Name=\"" << name << "\" format=\"ascii\">";
            for (size_t o = 0; o < n; ++o) f << (*row)[3 * o + c] << ' ';
            f << "</DataArray>";
        }
    if (extra)
        for (const auto& [name, v] : *extra) {
            f << "<DataArray type=\"Float32\" Name=\"" << name << "\" format=\"ascii\">";
            for (double x : v) f << x << ' ';
            f << "</DataArray>";
        }
    f << "</PointData></Piece></PolyData></VTKFile>";
}
} // namespace

// Level of the fluctuating pressure [dB re 20 uPa]: the mean is removed because the steady near-field term of a steady
// load (about T/(4 pi r^2)) is a constant offset, not sound.
double Acoustics::levelDb(int c, int o) const
{
    const double n = double(rows), mean = sum1[3 * o + c] / n;
    const double var = std::max(sum2[3 * o + c] / n - mean * mean, 0.0);
    return 20 * std::log10(std::max(std::sqrt(var), 1e-12) / 20e-6);
}

void Acoustics::writeLevels()
{
    if (rows < 2) return;
    const size_t nO = opt.observers.size();
    std::ofstream f(out + "/acoustics_levels.csv");
    f << std::setprecision(10) << "observer,x,y,z,OASPL_dB,OSPL_thickness_dB,OSPL_loading_dB\n";
    std::vector<std::pair<std::string, std::vector<double>>> lv{{"OASPL", {}}, {"OSPL_thickness", {}}, {"OSPL_loading", {}}};
    for (size_t o = 0; o < nO; ++o) {
        const double v[3] = {levelDb(2, int(o)), levelDb(0, int(o)), levelDb(1, int(o))};
        f << o << ',' << opt.observers[o][0] << ',' << opt.observers[o][1] << ',' << opt.observers[o][2] << ',' << v[0] << ',' << v[1] << ',' << v[2] << '\n';
        for (int c = 0; c < 3; ++c) lv[c].second.push_back(v[c]);
    }
    writePoints(out + "/acoustics_levels.vtp", opt.observers, {}, nullptr, &lv);
    if (vtk) {
        std::ofstream pvd(out + "/acoustics_paraview/acoustics.pvd");
        pvd << std::setprecision(12) << "<?xml version=\"1.0\"?>\n<VTKFile type=\"Collection\" version=\"0.1\"><Collection>\n";
        for (const auto& [t, name] : series) pvd << "<DataSet timestep=\"" << t << "\" file=\"" << name << "\"/>\n";
        pvd << "</Collection></VTKFile>\n";
    }
    std::printf("acoustics: OASPL %.1f to %.1f dB over %ld samples (fluctuating pressure); levels in %s/acoustics_levels.csv/.vtp%s\n",
                [&] { double m = 1e9; for (size_t o = 0; o < nO; ++o) m = std::min(m, levelDb(2, int(o))); return m; }(),
                [&] { double m = -1e9; for (size_t o = 0; o < nO; ++o) m = std::max(m, levelDb(2, int(o))); return m; }(),
                rows, out.c_str(), vtk ? ", time series in acoustics_paraview/" : "");
}

void Acoustics::flush(int end)
{
    const int count = end - flushed, nO = int(opt.observers.size());
    if (count <= 0) return;
    std::vector<double> thickness(size_t(nO) * count), loading(size_t(nO) * count);
    require(f1a_drain(f1a, end, thickness.data(), loading.data()));
    const double scale = 4.0 * PI;
    for (int k = 0; k < count; ++k) {
        if (flushed + k < firstRow) continue;
        csv << times[flushed + k];
        std::vector<double> row(3 * size_t(nO));
        for (int o = 0; o < nO; ++o) {
            const double a = thickness[size_t(o) * count + k] / scale, b = loading[size_t(o) * count + k] / scale;
            csv << ',' << a << ',' << b << ',' << a + b;
            const double v[3] = {a, b, a + b};
            for (int c = 0; c < 3; ++c) { row[3 * o + c] = v[c]; sum1[3 * o + c] += v[c]; sum2[3 * o + c] += v[c] * v[c]; }
        }
        csv << '\n';
        ++rows;
        if (vtk) {
            char name[32]; std::snprintf(name, sizeof name, "obs_%06ld.vtp", rows - 1);
            writePoints(out + "/acoustics_paraview/" + name, opt.observers, {{"p_thickness", 0}, {"p_loading", 1}, {"p_total", 2}}, &row);
            series.emplace_back(times[flushed + k], name);
        }
    }
    csv.flush();
    if (!csv) throw std::runtime_error("acoustics: cannot write " + out + "/acoustics.csv");
    flushed = end;
}

// Distance bound valid at every rotor angle: observer to rotation centre plus the largest face radius.
double Acoustics::farthest() const
{
    const auto c = center0.download();
    const bool rotating = mode != Mode::Static;
    double result = 0;
    for (const auto& x : opt.observers) {
        double toCentre = 0, radius = 0;
        if (rotating) {
            for (int d = 0; d < 3; ++d) toCentre += (x[d] - S.cfg.origin[d]) * (x[d] - S.cfg.origin[d]);
            toCentre = std::sqrt(toCentre);
        }
        for (int i = 0; i < faces; ++i) {
            double r2 = 0;
            for (int d = 0; d < 3; ++d) {
                const double v = c[3 * i + d] - (rotating ? S.cfg.origin[d] : x[d]);
                r2 += v * v;
            }
            radius = std::max(radius, std::sqrt(r2));
        }
        result = std::max(result, toCentre + radius);
    }
    return result;
}

} // namespace gf
