"""Parity of the GPU F1A (tools/gff1a.py) with the Python reference on every solver path.

The reference solver runs on the CPU in the same precision. Run: make test_f1a
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import torch
from foamacoustics import F1ASolver
from foamacoustics.io.surface import SurfaceChunk

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import gff1a  # noqa: E402

TOLERANCE = {torch.float64: 1e-11, torch.float32: 2e-3}


class Series:
    """Random smooth surface data held in memory."""

    density_kg_m3 = 1.225

    def __init__(self, dtype, uniform, per_frame, faces=173, times=211):
        g = torch.Generator().manual_seed(7)

        def rand(*shape):
            return torch.rand(*shape, generator=g, dtype=torch.float64) - 0.5

        self.dtype = dtype
        step = torch.full((times,), 2.0**-13, dtype=torch.float64)
        if not uniform:
            step = step * (1.0 + 0.6 * rand(times))
        t = 0.25 + torch.cumsum(step, 0)
        self.absolute_times_s = t.to(dtype)
        self.source_times_s = (t - t[0]).to(dtype)
        centers = 0.4 * rand(faces, 3)
        normals = rand(faces, 3)
        normals /= normals.norm(dim=1, keepdim=True)
        areas = 1e-3 * (1.0 + rand(faces))
        self.face_centers_m = centers.to(dtype)
        self.face_normals = normals.to(dtype)
        self.face_areas_m2 = areas.to(dtype)
        self.face_ids = torch.arange(faces)
        phase = 6.0 * rand(faces)
        wave = torch.sin(900.0 * t[:, None] + phase[None, :])
        self.pressure = (200.0 * wave + 20.0 * rand(times, faces)).to(dtype)
        self.velocity = (30.0 * wave[..., None] * rand(faces, 3) + rand(times, faces, 3)).to(dtype)
        self.geometry = {}
        if per_frame:
            # translating, breathing surface supplied frame by frame
            s = torch.sin(300.0 * t)[:, None, None]
            c = torch.cos(300.0 * t)[:, None, None]
            drift = torch.tensor([0.02, -0.01, 0.015], dtype=torch.float64)
            moved = centers[None] * (1.0 + 0.05 * s) + drift * s
            velocity = 300.0 * c * (0.05 * centers[None] + drift)
            acceleration = -(300.0**2) * s * (0.05 * centers[None] + drift)
            tilted = normals[None] + 0.1 * s * drift * 20
            tilted = tilted / tilted.norm(dim=2, keepdim=True)
            area = areas[None, :] * (1.0 + 0.1 * s[:, :, 0])
            self.geometry = {
                "face_centers_m": moved.to(dtype),
                "face_normals": tilted.to(dtype),
                "face_areas_m2": area.to(dtype),
                "surface_velocity_m_s": velocity.to(dtype),
                "surface_acceleration_m_s2": acceleration.to(dtype),
            }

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
                fluid_velocity_m_s=self.velocity[a:b],
                **{k: v[a:b] for k, v in self.geometry.items()},
            )


def relative_error(a, b):
    scale = float(b.abs().max())
    return float((a.cpu() - b.cpu()).abs().max()) / (scale if scale else 1.0)


def main():
    observers = [[1.1, 0.2, -0.3], [-0.1, 0.9, 0.7], [0.3, -1.4, 0.2]]
    worst = {torch.float64: 0.0, torch.float32: 0.0}
    failures, cases = [], 0
    grid = itertools.product(
        (torch.float64, torch.float32),
        ("fixed", "rigid", "per_frame"),
        (False, True),  # permeable
        (True, False),  # uniform source times
        (True, False),  # adjust_time_step
        (1.0e-5, None),  # response delay
    )
    for dtype, motion, permeable, uniform, adjust, delay in grid:
        series = Series(dtype, uniform, motion == "per_frame")
        options = dict(
            rpm=6000.0,
            permeable=permeable,
            moving_surface=motion != "fixed",
            adjust_time_step=adjust,
            response_delay_s=delay,
            chunk_size=32,
        )
        if motion == "rigid":
            options.update(omega_rad_s=[40.0, -25.0, 628.0], rotation_center_m=[0.01, 0.02, -0.03])
        solver = F1ASolver(series, **options)
        algorithms = ["auto"]
        if motion == "fixed" and uniform:
            algorithms.append("nonuniform")
        for algorithm in algorithms:
            reference = solver.predict(observers, algorithm=algorithm)
            for block in (1, 17, 256) if dtype == torch.float64 else (17,):
                cases += 1
                result = gff1a.predict(solver, observers, algorithm=algorithm, block_size=block)
                error = max(
                    relative_error(getattr(result, name), getattr(reference, name))
                    for name in ("thickness_pressure_pa", "loading_pressure_pa", "total_pressure_pa")
                )
                error = max(error, relative_error(result.maximum_delay_s, reference.maximum_delay_s))
                worst[dtype] = max(worst[dtype], error)
                assert result.propagation_algorithm == reference.propagation_algorithm
                assert float(reference.total_pressure_pa.abs().max()) > 0.0
                if not error <= TOLERANCE[dtype]:
                    failures.append((str(dtype), motion, permeable, uniform, adjust, delay, algorithm, block, error))
    # single observer and mean removal
    single = F1ASolver(Series(torch.float64, True, False), rpm=1.0)
    a = gff1a.predict(single, observers[0], remove_mean=True)
    b = single.predict(observers[0], remove_mean=True)
    assert a.total_pressure_pa.shape == b.total_pressure_pa.shape
    assert relative_error(a.total_pressure_pa, b.total_pressure_pa) < 1e-11
    # same rejection as the reference
    fast = F1ASolver(Series(torch.float64, True, False), rpm=1.0, moving_surface=True, omega_rad_s=[0, 0, 5000.0])
    for run in (lambda: fast.predict(observers), lambda: gff1a.predict(fast, observers)):
        try:
            run()
        except ValueError as error:
            assert "subsonic" in str(error)
        else:
            raise AssertionError("supersonic surface was accepted")

    for failure in failures[:20]:
        print("FAIL", failure)
    print(f"{cases - len(failures)}/{cases} cases pass")
    for dtype, value in worst.items():
        print(f"worst relative error {dtype}: {value:.3e}")
    sys.exit(bool(failures))


if __name__ == "__main__":
    main()
