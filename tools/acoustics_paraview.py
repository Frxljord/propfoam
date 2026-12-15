#!/usr/bin/env python3
"""Turn CASE/gf/acoustics.csv into ParaView files and report overall levels.

    python3 tools/acoustics_paraview.py CASE [--observers-file FILE] [--omega RAD_S] [--revs 3]

Writes CASE/gf/acoustics_paraview/acoustics.pvd (one .vtp per time step: points and a triangulated surface on the
observers; p_total, p_thickness, p_loading, and the constant fields OASPL, OSPL_thickness, OSPL_loading in dB re 20 uPa).

Levels use the fluctuating pressure only. The steady near-field term of a steady load (about T/(4 pi r^2)) is a constant
offset, not sound, so the mean over the window is removed before the RMS. The window is the last --revs revolutions.

gfrun does not store the observer positions. Without --observers-file the default of gfrun is assumed (100 observers on the
x >= 0 half sphere of radius 1.88 m); the file holds one "X Y Z" per line, or gfrun-style "--observer X Y Z" tokens.
"""
import argparse, csv, math, os
import numpy as np

PREF = 20e-6


def default_observers(n=100, radius=1.88):
    """The observers gfrun uses by default (polar axis +x, u = -y, v = -z)."""
    golden = math.pi * (3 - math.sqrt(5))
    out = []
    for i in range(n):
        c = (i + 0.5) / n
        s = math.sqrt(1 - c * c)
        t = golden * i
        out.append([radius * (c * 1 + s * (math.cos(t) * 0 + math.sin(t) * 0)),
                    radius * s * (-math.cos(t)), radius * s * (-math.sin(t))])
    return np.array(out)


def read_observers(path):
    text = open(path).read().replace("--observer", " ")
    v = np.array(text.split(), dtype=float)
    return v.reshape(-1, 3)


def levels(a, mask):
    w = a[mask]
    rms = np.sqrt(((w - w.mean(0)) ** 2).mean(0))
    return 20 * np.log10(np.maximum(rms, 1e-12) / PREF)


def surface(points):
    try:
        from scipy.spatial import ConvexHull
    except ImportError:
        return None
    hull, centre, tri = ConvexHull(points), points.mean(0), []
    for s in hull.simplices:
        a, b, c = points[s]
        n = np.cross(b - a, c - a)
        if n @ (a - centre) < 0:
            s = s[[0, 2, 1]]
            n = -n
        if -n[0] / np.linalg.norm(n) < 0.9:   # drop the flat cap of the half sphere (outward normal -x)
            tri.append(s)
    return np.array(tri)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("--observers-file")
    ap.add_argument("--omega", type=float, help="rotor speed [rad/s] (default: read from gf/acoustic_surface/meta.txt)")
    ap.add_argument("--revs", type=float, default=3)
    o = ap.parse_args()
    rows = list(csv.reader(open(f"{o.case}/gf/acoustics.csv")))
    d = np.array([[float(x) for x in r] for r in rows[1:]])
    t, th, ld, tot = d[:, 0], d[:, 1::3], d[:, 2::3], d[:, 3::3]
    pts = read_observers(o.observers_file) if o.observers_file else default_observers(tot.shape[1])
    if len(pts) != tot.shape[1]:
        raise SystemExit(f"{len(pts)} observers given, the CSV has {tot.shape[1]}")
    omega = o.omega
    meta = f"{o.case}/gf/acoustic_surface/meta.txt"
    if omega is None and os.path.exists(meta):
        for line in open(meta):
            if line.startswith("omega"):
                omega = float(np.linalg.norm([float(x) for x in line.split()[1:]]))
    if omega is None:
        raise SystemExit("give --omega")
    m = t >= t[-1] - o.revs * 2 * math.pi / omega
    oaspl, lt, ll = levels(tot, m), levels(th, m), levels(ld, m)
    print(f"window {t[m][0]:.5f}-{t[-1]:.5f} s, {m.sum()} samples; OASPL {oaspl.min():.1f}..{oaspl.max():.1f} dB")
    tri = surface(pts)
    out = f"{o.case}/gf/acoustics_paraview"
    os.makedirs(out, exist_ok=True)
    arr = lambda n, v: f'<DataArray type="Float32" Name="{n}" format="ascii">' + " ".join(f"{x:.6g}" for x in v) + "</DataArray>"
    n = len(pts)
    pvd = ['<?xml version="1.0"?>', '<VTKFile type="Collection" version="0.1"><Collection>']
    for i, ti in enumerate(t):
        if tri is not None:
            topo = ('<Polys><DataArray type="Int32" Name="connectivity" format="ascii">' + " ".join(map(str, tri.ravel())) +
                    '</DataArray><DataArray type="Int32" Name="offsets" format="ascii">' +
                    " ".join(str(3 * (k + 1)) for k in range(len(tri))) + "</DataArray></Polys>")
            cnt = f'NumberOfPolys="{len(tri)}" NumberOfVerts="0"'
        else:
            topo = ('<Verts><DataArray type="Int32" Name="connectivity" format="ascii">' + " ".join(map(str, range(n))) +
                    '</DataArray><DataArray type="Int32" Name="offsets" format="ascii">' +
                    " ".join(str(k + 1) for k in range(n)) + "</DataArray></Verts>")
            cnt = f'NumberOfVerts="{n}" NumberOfPolys="0"'
        f = f"obs_{i:04d}.vtp"
        with open(f"{out}/{f}", "w") as fh:
            fh.write('<?xml version="1.0"?><VTKFile type="PolyData" version="0.1"><PolyData>'
                     f'<Piece NumberOfPoints="{n}" {cnt}><Points><DataArray type="Float32" NumberOfComponents="3" format="ascii">'
                     + " ".join(f"{x:.6g}" for x in pts.ravel()) + f"</DataArray></Points>{topo}"
                     '<PointData Scalars="p_total">' + arr("p_total", tot[i]) + arr("p_thickness", th[i]) + arr("p_loading", ld[i]) +
                     arr("OASPL", oaspl) + arr("OSPL_thickness", lt) + arr("OSPL_loading", ll) + "</PointData></Piece></PolyData></VTKFile>")
        pvd.append(f'<DataSet timestep="{ti:.8g}" file="{f}"/>')
    pvd.append("</Collection></VTKFile>")
    open(f"{out}/acoustics.pvd", "w").write("\n".join(pvd))
    print(f"wrote {len(t)} steps to {out}/acoustics.pvd")


if __name__ == "__main__":
    main()
