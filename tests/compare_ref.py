#!/usr/bin/env python3
"""GPU twin vs OpenFOAM serial reference vs OpenFOAM multi-core run (same case, same settings).
usage: compare_ref.py SERIAL_CASE PARALLEL_CASE GPU_OUT_DIR [ITER]
  SERIAL_CASE/PARALLEL_CASE: log.simpleFoam, postProcessing/forcesPropeller/0/{force,moment}.dat, ITER/<fields>
  GPU_OUT_DIR: forces.csv, log.csv (gfrun --out), ITER/<fields> (gfrun --write GPU_OUT_DIR/ITER)
Acceptance: |GPU - serial| must be of the order of |multi-core - serial|.
"""
import re, sys
import numpy as np

ser, par, gpu = sys.argv[1:4]
it_f = sys.argv[4] if len(sys.argv) > 4 else "50"

def of_forces(c):
    def dat(p):
        return np.array([l.replace("(", " ").replace(")", " ").split() for l in open(p) if l.strip() and not l.startswith("#")], float)
    F, M = dat(f"{c}/postProcessing/forcesPropeller/0/force.dat"), dat(f"{c}/postProcessing/forcesPropeller/0/moment.dat")
    return {int(r[0]): (r[3], m[3]) for r, m in zip(F, M)}

def of_res(c):
    out, it = {}, 0
    for l in open(f"{c}/log.simpleFoam"):
        m = re.match(r"^Time = (\d+)", l)
        if m: it = int(m.group(1)); continue
        m = re.search(r"Solving for (\w+), Initial residual = ([-\d.e+]+), Final residual = ([-\d.e+]+), No Iterations (\d+)", l)
        if m:
            d = out.setdefault(it, {})
            if m.group(1) not in d: d[m.group(1)] = (float(m.group(2)), int(m.group(4)))  # first solve of the iteration
    return out

def gpu_forces():
    g = {}
    for l in open(f"{gpu}/forces.csv").read().splitlines()[1:]:
        p = l.split(",")
        if len(p) == 9: g[int(p[0])] = (float(p[3]), float(p[8]))
    return g

def gpu_res():
    lines = open(f"{gpu}/log.csv").read().splitlines()
    hdr = lines[0].split(","); out = {}
    for l in lines[1:]:
        p = l.split(",")
        out[int(p[0])] = {k: float(v) for k, v in zip(hdr[2:9], p[2:9])}
    return out

S, P, G = of_forces(ser), of_forces(par), gpu_forces()
RS, RP, RG = of_res(ser), of_res(par), gpu_res()
print("thrust Fz [N] and torque Mz [N m]; relative differences to the serial OpenFOAM run")
print(f"{'it':>4} {'Fz serial':>11} {'dFz GPU':>10} {'dFz 48c':>10} | {'Mz serial':>11} {'dMz GPU':>10} {'dMz 48c':>10} | p init res: {'serial':>9} {'GPU':>9} {'48c':>9}")
rows = []
for i in sorted(S):
    if i not in G or i not in P: continue
    fs, ms = S[i]
    dg, dp = (G[i][0] - fs) / abs(fs), (P[i][0] - fs) / abs(fs)
    mg, mp = (G[i][1] - ms) / abs(ms), (P[i][1] - ms) / abs(ms)
    rows.append((i, abs(dg), abs(dp), abs(mg), abs(mp)))
    if i in (1, 2, 3, 5, 10, 20, 30, 40, 50) or i == max(S):
        print(f"{i:4d} {fs:11.6f} {dg:10.2e} {dp:10.2e} | {ms:11.6f} {mg:10.2e} {mp:10.2e} | {RS[i]['p'][0]:20.3e} {RG[i]['p']:9.3e} {RP[i]['p'][0]:9.3e}")
r = np.array(rows)
print(f"max over iterations |dFz|: GPU {r[:,1].max():.2e}  48-core {r[:,2].max():.2e}   |dMz|: GPU {r[:,3].max():.2e}  48-core {r[:,4].max():.2e}")

# per-iteration GAMG / smoother iteration counts equal?
same = sum(1 for i in RS if i in RG and abs(RS[i]['p'][0] - RG[i]['p']) <= 1e-6 * RS[i]['p'][0])
print(f"iterations whose first p initial residual agrees with serial to 1e-6 rel: GPU {same}/{len(RS)}")

def internal(path, nc):
    raw = open(path, "rb").read()
    m = re.search(rb"internalField\s+nonuniform\s+List<\w+>\s*(\d+)\s*\(", raw)
    n = int(m.group(1)); body = raw[m.end():]
    if re.search(rb"format\s+binary", raw[:2000]):
        return np.frombuffer(body[: n * nc * 8], dtype="<f8").reshape(n, nc).squeeze()
    txt = body.decode()
    if nc == 1:
        return np.array(txt.split(None, n)[:n], float)
    return np.array([v.split() for v in re.findall(r"\(([^()]*)\)", txt)[:n]], float)

print(f"\nfields at {it_f}: ||x - x_serial||_2 / ||x_serial||_2")
print(f"{'field':9s} {'GPU':>10} {'48-core':>10}")
for name, nc in [("U", 3), ("p", 1), ("k", 1), ("omega", 1), ("nut", 1), ("gammaInt", 1)]:
    s = internal(f"{ser}/{it_f}/{name}", nc)
    g = internal(f"{gpu}/{it_f}/{name}", nc); p = internal(f"{par}/{it_f}/{name}", nc)
    ns = np.linalg.norm(s)
    print(f"{name:9s} {np.linalg.norm(g - s)/ns:10.2e} {np.linalg.norm(p - s)/ns:10.2e}")
