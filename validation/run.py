#!/usr/bin/env python3
"""Run 50 steady iterations of every pressure backend x sweep order x precision combination.

usage: validation/run.py CASE [--binary build/gfrun] [--start 5000] [--iters 50] [--only NAME ...]

CASE is a steady MRF case already solved to --start. It is not modified: each run works in a
temporary directory that links to it. A run starts once no other process has used the GPU for
--idle seconds, and is repeated if another process appears while it is iterating.
Results go to validation/results/<name>/. Combinations that are already there are skipped.
"""
import argparse, itertools, math, os, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRESSURE = ["amgx", "exact", "chebyshev"]
SWEEPS = ["ordered", "coloured"]
PRECISION = ["fp64", "fastest"]
ELEVATIONS = range(-90, 91, 10)  # observers in the x-z plane (rotor axis: z)
RADIUS = 1.88


def settings(p, s, q):
    low = q == "fastest"
    e = dict(pressureSolver=p, sweeps=s,
             pressureAssembly=32 if low else 64, pressureMatrix=32 if low else 64,
             pressureVcycle=16 if low and p == "chebyshev" else 64, pressureCG="off",
             momentumAssembly=32 if low else 64, momentumSweeps=32 if low and s == "coloured" else 64,
             turbulenceAssembly=32 if low else 64, turbulenceSweeps=32 if low and s == "coloured" else 64)
    return "".join(f"{k:20s}{v};\n" for k, v in e.items())


def others(own=None):
    out = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
    return {int(x) for x in out.split()} - {own}


def wait_idle(seconds):
    since = time.time()
    while time.time() - since < seconds:
        if others():
            since = time.time()
        time.sleep(1)


def run(a, name, combo):
    dest = HERE / "results" / name
    while True:
        wait_idle(a.idle)
        with tempfile.TemporaryDirectory(dir=a.tmp) as t:
            t = Path(t)
            case = t / "case"; case.mkdir()
            for d in ["0", "constant", "system", a.start]:
                (case / d).symlink_to(a.case.resolve() / d)
            (t / "settings").write_text(settings(*combo))
            out = t / "out"
            cmd = [str(a.binary.resolve()), str(case), "--start", a.start, "--iters", str(a.iters), "--fixed-iters",
                   "--forces-every", "1", "--out", str(out), "--settings", str(t / "settings"), "--acoustic-freq", "20000", "--no-acoustic-vtk"]
            for e in ELEVATIONS:
                r = math.radians(e)
                cmd += ["--observer", f"{RADIUS * math.cos(r):.9f}", "0", f"{RADIUS * math.sin(r):.9f}"]
            t0 = time.time(); shared = False
            with open(t / "run.log", "w") as log:
                proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
                while proc.poll() is None:
                    csv = out / "log.csv"
                    iterating = not csv.exists() or csv.read_text().count("\n") <= a.iters
                    if iterating and others(proc.pid):
                        shared = True; proc.terminate(); proc.wait(); break
                    time.sleep(0.5)
            text = (t / "run.log").read_text()
            if shared:
                print(f"{name}: another process used the GPU, retrying", flush=True); continue
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "run.log").write_text(text.replace(str(t), "<tmp>"))
            (dest / "settings").write_text(settings(*combo))
            if proc.returncode:
                print(f"{name}: FAILED ({proc.returncode})\n{text[-2000:]}", flush=True); return False
            for f in ["log.csv", "forces.csv", "acoustics_levels.csv"]:
                shutil.copy(out / f, dest / f)
            done = re.search(r"done: .*", text)
            print(f"{name}: {done[0] if done else '?'} | wall {time.time() - t0:.0f} s", flush=True)
            return True


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("case", type=Path)
ap.add_argument("--binary", type=Path, default=HERE.parent / "build/gfrun")
ap.add_argument("--start", default="5000")
ap.add_argument("--iters", type=int, default=50)
ap.add_argument("--idle", type=float, default=15)
ap.add_argument("--tmp", type=Path, default=None, help="where the temporary run directories go")
ap.add_argument("--only", nargs="+")
a = ap.parse_args()
ok = True
for combo in itertools.product(PRESSURE, SWEEPS, PRECISION):
    name = "-".join(combo)
    if (a.only and name not in a.only) or (HERE / "results" / name / "acoustics_levels.csv").exists():
        continue
    ok &= run(a, name, combo)
sys.exit(not ok)
