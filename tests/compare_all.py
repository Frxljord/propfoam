#!/usr/bin/env python3
"""Differences to the 1-core OpenFOAM run at iteration 50, for every variant (run from gpufoam/cases)."""
import re, numpy as np
src = open('../tests/compare_ref.py').read()
exec(src[src.index('def internal'):src.index('print(f"\\nfields')])

def of_series(c):
    def dat(p): return np.array([l.replace('(', ' ').replace(')', ' ').split() for l in open(p) if l.strip() and not l.startswith('#')], float)
    return dat(f'{c}/postProcessing/forcesPropeller/0/force.dat')[:, 3], dat(f'{c}/postProcessing/forcesPropeller/0/moment.dat')[:, 3]
def gf_series(d):
    r = [l.split(',') for l in open(f'{d}/forces.csv').read().splitlines()[1:]]
    return np.array([float(x[3]) for x in r]), np.array([float(x[8]) for x in r])
def brae_series(c):   # per-iteration "Sum of forces/moments" lines already include rhoInf
    t = open(f'{c}/log.brae').read()
    return (np.array([float(x) for x in re.findall(r"Sum of forces\s+Total\s+: \(\S+ \S+ (\S+)\)", t)]),
            np.array([float(x) for x in re.findall(r"Sum of moments\s+Total\s+: \(\S+ \S+ (\S+)\)", t)]))

groups = [
    ("kOmegaSSTGamma case (original), reference: OpenFOAM 1 core", 'ser050',
     [("OpenFOAM 48 cores", 'par050', of_series('par050')), ("GPU exact", 'ser050/gfg', gf_series('ser050/gfg')),
      ("GPU coloured", 'ser050/gfc2', gf_series('ser050/gfc2'))], ['U', 'p', 'k', 'omega', 'nut', 'gammaInt']),
    ("kOmegaSST case (brae-compatible wall functions), reference: OpenFOAM 1 core", 'sst050',
     [("OpenFOAM 48 cores", 'sst050p', of_series('sst050p')), ("brae", 'brae050', brae_series('brae050'))], ['U', 'p', 'k', 'omega', 'nut']),
]
nc = {'U': 3}
for title, ref, variants, fields in groups:
    F0, M0 = of_series(ref)
    print(f"\n{title}  (Fz50 = {F0[49]:.5f} N, Mz50 = {M0[49]:.6f} N m)")
    hdr = f"{'variant':20s} {'dFz@50':>9} {'dMz@50':>9} {'max|dFz|':>9} {'max|dMz|':>9} | " + " ".join(f"{f:>9}" for f in fields)
    print(hdr); print('-' * len(hdr))
    for name, d, (F, M) in variants:
        n = min(50, len(F))
        dF = (F[:n] - F0[:n]) / np.abs(F0[:n]); dM = (M[:n] - M0[:n]) / np.abs(M0[:n])
        fr = []
        for f in fields:
            a = internal(f'{ref}/50/{f}', nc.get(f, 1)); b = internal(f'{d}/50/{f}', nc.get(f, 1))
            fr.append(np.linalg.norm(b - a) / np.linalg.norm(a))
        print(f"{name:20s} {dF[-1]:+9.2e} {dM[-1]:+9.2e} {np.abs(dF).max():9.2e} {np.abs(dM).max():9.2e} | " + " ".join(f"{x:9.2e}" for x in fr))
print("\nfields: ||x - x_1core||_2 / ||x_1core||_2 over all cells; max|d|: over iterations 1..50 (early iterations pass near zero thrust)")
