#!/usr/bin/env python3
"""Plot validation/results/ into validation/figures/ and print the README tables."""
import csv, math, shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401  (registers the "science" style)

HERE = Path(__file__).resolve().parent
RHO, OMEGA, D = 1.225, 685.0766379928142, 0.254
N = OMEGA / (2 * math.pi)
PRESSURE = {"amgx": ("AMGX", "#2a78d6"), "exact": ("Exact", "#eb6834"), "chebyshev": ("Chebyshev", "#1baf7a")}
SWEEPS = {"ordered": "OpenFOAM-order sweeps", "coloured": "Coloured sweeps"}
PRECISION = {"fp64": ("FP64", "-", 2.6), "fastest": ("fastest", (0, (4, 2)), 1.4)}
# the runs that are plotted; the printed table has all of them
SHOWN = {
    ("exact", "ordered", "fp64"): ("Exact, OpenFOAM order, FP64", dict(color="#eb6834", ls="-", lw=2.4, alpha=0.6)),
    ("exact", "ordered", "fastest"): ("Exact, OpenFOAM order, fastest", dict(color="black", ls=(0, (4, 3)), lw=0.9)),
    ("amgx", "coloured", "fastest"): ("AMGX, coloured, fastest", dict(color="#2a78d6", ls="-.", lw=1.3)),
    ("chebyshev", "coloured", "fastest"): ("Chebyshev, coloured, fastest", dict(color="#1baf7a", ls="-", lw=1.3)),
}
plt.style.use(["science"] if shutil.which("latex") and shutil.which("dvipng") else ["science", "no-latex"])


def read(path):
    rows = list(csv.DictReader(open(path)))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


runs = {}
for p in PRESSURE:
    for s in SWEEPS:
        for q in PRECISION:
            d = HERE / "results" / f"{p}-{s}-{q}"
            runs[p, s, q] = dict(log=read(d / "log.csv"), forces=read(d / "forces.csv"), noise=read(d / "acoustics_levels.csv"))


def figure(name, rows, x, xlabel, get, logy=False):
    fig, ax = plt.subplots(len(rows), 1, figsize=(6, 2.1 * len(rows) + 0.9), sharex=True, squeeze=False, layout="constrained")
    ax = ax[:, 0]
    ax[-1].set_xlabel(xlabel)
    for a, (key, label) in zip(ax, rows):
        for run, (name_, style) in SHOWN.items():
            a.plot(x(runs[run]), get(runs[run], key), label=name_, **style)
        if logy:
            a.set_yscale("log")
        a.set_ylabel(label)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside upper center", ncol=2, fontsize=7)
    fig.savefig(HERE / "figures" / f"{name}.png", dpi=200, facecolor="white")
    plt.close(fig)


def coefficient(r, key):   # forces.csv holds one half of the two-bladed rotor
    f = r["forces"]
    return 2 * f["Fz"] / (RHO * N**2 * D**4) if key == "CT" else 2 * np.abs(f["Mz"]) / (RHO * N**2 * D**5)


(HERE / "figures").mkdir(exist_ok=True)
it = lambda r: r["log"]["iter"]
figure("coefficients", [("CT", "$C_T$"), ("CQ", "$C_Q$")], lambda r: r["forces"]["iter"], "Iteration", coefficient)
figure("residuals", [("p", "p"), ("Ux", "$U_x$"), ("k", "k"), ("omega", "ω"), ("gammaInt", "γ")], it, "Iteration", lambda r, k: r["log"][k], logy=True)

noise = next(iter(runs.values()))["noise"]
print("noise columns:", list(noise))
col = next(k for k in noise if "oaspl" in k.lower())


def elevation(r):
    return np.arange(-90, 91, 10)


def level(r, key):
    v = r["noise"][col].copy()
    v[[0, -1]] = np.nan   # on the axis steady loading radiates nothing
    return v


figure("noise", [("oaspl", "OASPL [dB re 20 μPa]")], elevation, "Elevation from the rotor plane [°]", level)

ref = runs["amgx", "ordered", "fp64"]
ct0, cq0 = coefficient(ref, "CT").mean(), coefficient(ref, "CQ").mean()
print("| Pressure | Sweeps | Precision | ms/iteration | C_T | vs ref | C_Q | vs ref | max noise difference |")
print("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
for (p, s, q), r in runs.items():
    t = r["log"]["time_s"]
    ms = 1e3 * np.median(np.diff(t)[9:])
    ct, cq = coefficient(r, "CT").mean(), coefficient(r, "CQ").mean()
    dn = np.nanmax(np.abs(level(r, "") - level(ref, "")))
    print(f"| {PRESSURE[p][0]} | {'OpenFOAM order' if s == 'ordered' else 'coloured'} | {PRECISION[q][0]} | {ms:.0f} | {ct:.5f} | {100 * (ct / ct0 - 1):+.2f}% | {cq:.6f} | {100 * (cq / cq0 - 1):+.2f}% | {dn:.2f} dB |")
