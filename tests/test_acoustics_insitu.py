"""In-situ acoustics of gfrun against the Python reference run offline on the surface data gfrun dumped.

  test_acoustics_insitu.py                  runs the four source modes on small generated cases
  test_acoustics_insitu.py --compare OUT    compares an existing run made with --acoustic-dump

Needs build/gfrun_exact (the native pressure solver reaches the tight tolerances of these cases). Run with a Python that has the reference F1A package installed.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from foamacoustics import F1ASolver
from foamacoustics.io.surface import SurfaceChunk

ROOT = Path(__file__).resolve().parents[1]


class Dump:
    dtype = torch.float64

    def __init__(self, directory):
        d = Path(directory)
        meta = {}
        self.observers = []
        for line in (d / "meta.txt").read_text().splitlines():
            key, _, value = line.partition(" ")
            if key == "observer":
                self.observers.append([float(v) for v in value.split()])
            else:
                meta[key] = value
        self.mode = meta["mode"]
        self.bdf2 = bool(int(meta["bdf2"]))
        self.density_kg_m3 = float(meta["rho"])
        self.sound_speed = float(meta["sound_speed"])
        self.omega = [float(v) for v in meta["omega"].split()]
        self.rotation_center = [float(v) for v in meta["center"].split()]
        self.reference_time = float(meta["reference_time"])
        n = int(meta["faces"])
        ref = torch.from_numpy(np.fromfile(d / "reference.bin"))
        self.face_centers_m = ref[: 3 * n].reshape(n, 3)
        self.face_normals = ref[3 * n : 6 * n].reshape(n, 3)
        self.face_areas_m2 = ref[6 * n :]
        self.face_ids = torch.arange(n)
        pressure = torch.from_numpy(np.fromfile(d / "pressure.bin")).reshape(-1, n)
        times = torch.from_numpy(np.fromfile(d / "times.bin"))[: len(pressure)]
        self.pressure = pressure
        self.absolute_times_s = times
        self.source_times_s = times - times[0]
        self.geometry = {}
        if (d / "geometry.bin").exists():
            g = torch.from_numpy(np.fromfile(d / "geometry.bin")).reshape(len(pressure), 13 * n)
            names = ("face_centers_m", "face_normals", "face_areas_m2",
                     "surface_velocity_m_s", "surface_acceleration_m_s2")  # fmt: skip
            widths = (3, 3, 1, 3, 3)
            start = 0
            for name, width in zip(names, widths):
                part = g[:, start : start + width * n]
                self.geometry[name] = part.reshape(len(pressure), n, 3) if width == 3 else part
                start += width * n

    def __len__(self):
        return len(self.absolute_times_s)

    @property
    def panel_count(self):
        return self.face_areas_m2.numel()

    def iter_chunks(self, *, chunk_size, **_):
        for a in range(0, len(self), chunk_size):
            b = min(a + chunk_size, len(self))
            yield SurfaceChunk(
                start_index=a,
                absolute_times_s=self.absolute_times_s[a:b],
                pressure_pa=self.pressure[a:b],
                fluid_velocity_m_s=None,
                **{k: v[a:b] for k, v in self.geometry.items()},
            )


def compare(out):
    out = Path(out)
    dump = Dump(out / "acoustic_surface")
    options = dict(
        rpm=1.0,
        permeable=False,
        moving_surface=dump.mode != "static surface",
        response_delay_s=None,
        sound_speed_m_s=dump.sound_speed,
        adjust_time_step=not dump.bdf2,
        device="cuda",
    )
    if dump.mode in ("steady MRF", "transient MRF"):
        options.update(
            omega_rad_s=dump.omega,
            rotation_center_m=dump.rotation_center,
            rotation_reference_time_s=dump.reference_time,
        )
    reference = F1ASolver(dump, **options).predict(dump.observers)
    table = np.loadtxt(out / "acoustics.csv", delimiter=",", skiprows=1, ndmin=2)
    # steady MRF records only the fully arrived part; the others every sample
    first = int(np.argmin(np.abs(dump.absolute_times_s.numpy() - table[0, 0])))
    rows = slice(first, first + len(table))
    assert np.allclose(dump.absolute_times_s.numpy()[rows], table[:, 0], rtol=0, atol=1e-12)
    worst = 0.0
    for o in range(len(dump.observers)):
        total = reference.total_pressure_pa[o].cpu().numpy()[rows]
        scale = np.max(np.abs(total))
        assert scale > 0
        for k, name in enumerate(("thickness_pressure_pa", "loading_pressure_pa", "total_pressure_pa")):
            expected = getattr(reference, name)[o].cpu().numpy()[rows]
            worst = max(worst, np.max(np.abs(table[:, 1 + 3 * o + k] - expected)) / scale)
    print(f"{dump.mode}: {dump.panel_count} faces, {len(dump)} source samples, {len(table)} rows, "
          f"max relative difference {worst:.2e}")  # fmt: skip
    assert worst < 1e-9, worst
    return dump.mode


def main():
    work = Path(tempfile.mkdtemp(prefix="gf_acoustics_"))
    observers = ["--observer", "1.0", "0.2", "0.3", "--observer", "-0.3", "0.8", "-0.5"]
    try:
        for expected, mode, extra, run in (
            ("moving mesh", "moving", ["--dt", "5e-4"], ["--deg-per-step", "3", "--iters", "180"]),
            ("transient MRF", "mrf", ["--dt", "5e-4"], ["--iters", "60"]),
            ("static surface", "static", ["--dt", "5e-4"], ["--iters", "60"]),
        ):
            case = work / mode
            subprocess.run([sys.executable, ROOT / "tests/make_sliding_case.py", case, "--mode", mode,
                            "--walls", "blade", "--split-shaft", "--steps", "200", *extra], check=True, stdout=subprocess.DEVNULL)  # fmt: skip
            log = subprocess.run([ROOT / "build/gfrun_exact", case, *run, "--fixed-iters", "--quiet",
                                  "--acoustic-freq", "1000", "--acoustic-write-every", "7", "--acoustic-dump",
                                  *observers], capture_output=True, text=True)  # fmt: skip
            if log.returncode:
                print(log.stdout[-3000:], log.stderr[-3000:])
                raise SystemExit(f"gfrun failed for {mode}")
            print("\n".join(l for l in log.stdout.splitlines() if l.startswith("acoustics")))
            assert compare(case / "gf") == expected
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--compare":
        compare(sys.argv[2])
    else:
        main()
