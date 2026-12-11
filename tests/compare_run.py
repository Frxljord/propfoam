#!/usr/bin/env python3
"""Compare a gfrun result with the OpenFOAM run of the same case.
usage: compare_run.py OF_CASE GF_CASE [ITER]
OF: postProcessing/forcesPropeller/0/{force,moment}.dat, ITER/{U,p,k,omega,nut,gammaInt} (reconstructed)
GF: gf/forces.csv, gf/log.csv, gf/ITER/{...}
"""
import re, sys, numpy as np

ofc, gfc = sys.argv[1], sys.argv[2]
it = sys.argv[3] if len(sys.argv) > 3 else "2000"

def dat(path):
    rows = [l.replace("(", " ").replace(")", " ").split() for l in open(path) if not l.startswith("#") and l.strip()]
    return np.array(rows, float)

F = dat(f"{ofc}/postProcessing/forcesPropeller/0/force.dat")
M = dat(f"{ofc}/postProcessing/forcesPropeller/0/moment.dat")
rows = []
for l in open(f"{gfc}/gf/forces.csv").read().splitlines()[1:]:
    p = l.strip().split(",")
    if len(p) == 9 and p[0].isdigit():
        rows.append(tuple(map(float, p)))
G = np.array(rows, dtype=[(n, float) for n in "iter,Fx,Fy,Fz,Fpz,Fvz,Mx,My,Mz".split(",")])
of = {int(r[0]): (r[3], M[i, 3]) for i, r in enumerate(F)}
print(f"{'iter':>6} {'Fz OF':>11} {'Fz GPU':>11} {'dFz %':>8} {'Mz OF':>11} {'Mz GPU':>11} {'dMz %':>8}")
for g in G:
    i = int(g["iter"])
    if i in of and (i % 250 == 0 or i == int(G["iter"][-1]) or i in (1, 10, 50, 100)):
        fz, mz = of[i]
        print(f"{i:6d} {fz:11.5f} {g['Fz']:11.5f} {100*(g['Fz']-fz)/abs(fz):8.3f} {mz:11.6f} {g['Mz']:11.6f} {100*(g['Mz']-mz)/abs(mz):8.3f}")
# average over the last 200 iterations (both runs oscillate slightly)
last = [i for i in G["iter"].astype(int) if i > int(G["iter"][-1]) - 200 and i in of]
if last:
    gsel = np.isin(G["iter"].astype(int), last)
    fo = np.mean([of[i][0] for i in last]); mo = np.mean([of[i][1] for i in last])
    fg = G["Fz"][gsel].mean(); mg = G["Mz"][gsel].mean()
    print(f"mean last 200: thrust OF {fo:.5f} GPU {fg:.5f} ({100*(fg-fo)/abs(fo):+.3f}%) | torque OF {mo:.6f} GPU {mg:.6f} ({100*(mg-mo)/abs(mo):+.3f}%)")

def internal(path, nc):
    raw = open(path, "rb").read()
    m = re.search(rb"internalField\s+nonuniform\s+List<\w+>\s*(\d+)\s*\(", raw)
    n = int(m.group(1)); body = raw[m.end():]
    binary = b"format      binary" in raw[:2000] or b"format binary" in raw[:2000]
    if binary:
        return np.frombuffer(body[: n * nc * 8], dtype="<f8").reshape(n, nc).squeeze()
    txt = body.decode()
    if nc == 1:
        return np.array(txt.split(None, n)[:n], float)
    vals = re.findall(r"\(([^()]*)\)", txt)[:n]
    return np.array([v.split() for v in vals], float)

print(f"\nfields at {it}: rel = |GPU-OF|_2/|OF|_2, max = max|GPU-OF|/max|OF|")
for name, nc in [("U", 3), ("p", 1), ("k", 1), ("omega", 1), ("nut", 1), ("gammaInt", 1)]:
    try:
        a = internal(f"{ofc}/{it}/{name}", nc); b = internal(f"{gfc}/gf/{it}/{name}", nc)
    except Exception as e:
        print(f"  {name}: skipped ({e})"); continue
    d = b - a
    print(f"  {name:9s} rel {np.linalg.norm(d)/np.linalg.norm(a):.3e}  max {np.abs(d).max()/np.abs(a).max():.3e}")
