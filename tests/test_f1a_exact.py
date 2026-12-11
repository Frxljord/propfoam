"""GPU F1A against an exact solution, independent of both solvers' discretisation.

A few rotating panels with unsteady pressure. Reference: Farassat Formulation 1 with every emission time tau
solved from t = tau + |x - y(tau)|/c to round-off, and the observer-time derivative taken numerically:
    4 pi p = d/dt sum A [rho v_n + L_r / c] / (r (1 - M_r))  +  sum A L_r / (r^2 (1 - M_r)),   L = p n
The error of the GPU result must vanish as the sampling is refined. The same comparison without the
p dn/dt term (arXiv:2606.07081, Eq. 11, term 5) does not converge.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from foamacoustics import F1ASolver

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import gff1a  # noqa: E402
from test_f1a import Series  # noqa: E402

C, RHO, OMEGA = 343.0, 1.225, 700.0
T0, DURATION = 0.25, 0.03
OBSERVERS = np.array([[1.0, 0.3, 0.5], [0.25, -0.1, 0.12]])
CENTERS = np.array([[0.12, 0.0, 0.01], [0.0, 0.15, -0.01], [-0.08, -0.05, 0.0], [0.03, -0.11, 0.02]])
NORMALS = np.array([[0.2, 0.9, 0.4], [-0.7, 0.1, 0.7], [0.1, -0.8, -0.6], [0.5, 0.5, -0.7]])
NORMALS /= np.linalg.norm(NORMALS, axis=1, keepdims=True)
AREAS = np.array([1.0e-3, 1.5e-3, 0.8e-3, 1.2e-3])


def pressure(tau, face):
    return 150.0 + 40.0 * face + 80.0 * np.sin(1900.0 * tau + face)


def rotate(v, tau):
    a = OMEGA * (tau - T0)
    c, s = np.cos(a), np.sin(a)
    return np.stack((c * v[0] - s * v[1], s * v[0] + c * v[1], np.full_like(a, v[2])), -1)


def integrands(t, x, face):
    """(thickness part, loading part, near field) of Formulation 1 at observer times t."""
    tau = t - np.linalg.norm(x - CENTERS[face]) / C
    for _ in range(60):  # Newton on tau + r(tau)/c - t = 0; subsonic, so it converges
        y = rotate(CENTERS[face], tau)
        v = np.cross([0, 0, OMEGA], y)
        d = x - y
        r = np.linalg.norm(d, axis=-1)
        step = (tau + r / C - t) / (1.0 - np.sum(v * d, -1) / (r * C))
        tau = tau - step
    assert np.max(np.abs(step)) < 1e-13
    y = rotate(CENTERS[face], tau)
    v = np.cross([0, 0, OMEGA], y)
    n = rotate(NORMALS[face], tau)
    d = x - y
    r = np.linalg.norm(d, axis=-1)
    rh = d / r[:, None]
    doppler = 1.0 - np.sum(v * rh, -1) / C
    lr = pressure(tau, face) * np.sum(n * rh, -1)
    vn = np.sum(v * n, -1)
    area = AREAS[face]
    return (
        area * RHO * vn / (r * doppler),
        area * lr / (C * r * doppler),
        area * lr / (r * r * doppler),
    )


def tdnv(t, x, face):
    """Term 5 of Eq. 11: A p (dn/dt . r) / (c r (1 - M_r)^2) at the emission time."""
    tau = t - np.linalg.norm(x - CENTERS[face]) / C
    for _ in range(60):
        y = rotate(CENTERS[face], tau)
        v = np.cross([0, 0, OMEGA], y)
        d = x - y
        r = np.linalg.norm(d, axis=-1)
        tau = tau - (tau + r / C - t) / (1.0 - np.sum(v * d, -1) / (r * C))
    y = rotate(CENTERS[face], tau)
    v = np.cross([0, 0, OMEGA], y)
    n = rotate(NORMALS[face], tau)
    d = x - y
    r = np.linalg.norm(d, axis=-1)
    rh = d / r[:, None]
    doppler = 1.0 - np.sum(v * rh, -1) / C
    ndot = np.cross([0, 0, OMEGA], n)
    return AREAS[face] * pressure(tau, face) * np.sum(ndot * rh, -1) / (C * r * doppler**2)


def exact(t, x):
    h = 2.0e-7
    thickness = loading = correction = 0.0
    for face in range(len(AREAS)):
        plus, minus = integrands(t + h, x, face), integrands(t - h, x, face)
        thickness = thickness + (plus[0] - minus[0]) / (2 * h)
        loading = loading + (plus[1] - minus[1]) / (2 * h) + integrands(t, x, face)[2]
        correction = correction + tdnv(t, x, face)
    four_pi = 4 * np.pi
    return thickness / four_pi, loading / four_pi, correction / four_pi


def panels(times):
    series = Series(torch.float64, True, False, faces=len(AREAS), times=len(times))
    series.absolute_times_s = torch.from_numpy(times)
    series.source_times_s = torch.from_numpy(times - times[0])
    series.face_centers_m = torch.from_numpy(CENTERS)
    series.face_normals = torch.from_numpy(NORMALS)
    series.face_areas_m2 = torch.from_numpy(AREAS)
    series.pressure = torch.from_numpy(np.stack([pressure(times, f) for f in range(len(AREAS))], 1))
    return series


def main():
    errors = {}
    for bdf2 in (False, True):
        print("\nderivative:", "BDF2" if bdf2 else "backward Euler (default)")
        print("  samples/rev   dt [s]     max error thickness   loading    loading if p dn/dt is dropped")
        errors[bdf2] = []
        for per_rev in (90, 180, 360, 720, 1440, 2880):
            dt = 2 * np.pi / OMEGA / per_rev
            times = T0 + dt * np.arange(int(DURATION / dt))
            solver = F1ASolver(
                panels(times), rpm=1.0, permeable=False, moving_surface=True, omega_rad_s=[0.0, 0.0, OMEGA],
                rotation_center_m=[0.0, 0.0, 0.0], rotation_reference_time_s=T0, density_kg_m3=RHO,
                sound_speed_m_s=C, response_delay_s=None, adjust_time_step=not bdf2,
            )  # fmt: skip
            result = gff1a.predict(solver, OBSERVERS.tolist())
            e_thick = e_load = e_without = 0.0
            for o, x in enumerate(OBSERVERS):
                arrived = times > T0 + (np.linalg.norm(x) + 0.16) / C + 4 * 2 * np.pi / OMEGA / 90
                t = times[arrived] + dt * 1e-6  # the solvers' observer times
                thickness, loading, correction = exact(t, x)
                got_t = result.thickness_pressure_pa[o].numpy()[arrived]
                got_l = result.loading_pressure_pa[o].numpy()[arrived]
                scale = np.max(np.abs(thickness + loading))
                e_thick = max(e_thick, np.max(np.abs(got_t - thickness)) / scale)
                e_load = max(e_load, np.max(np.abs(got_l - loading)) / scale)
                e_without = max(e_without, np.max(np.abs(got_l - (loading - correction))) / scale)
            errors[bdf2].append(max(e_thick, e_load))
            print(f"  {per_rev:8d}   {dt:.2e}      {e_thick:9.2e}        {e_load:9.2e}          {e_without:9.2e}")
    for bdf2, minimum_ratio in ((False, 1.8), (True, 3.0)):
        ratio = errors[bdf2][-2] / errors[bdf2][-1]
        print(f"error reduction on halving dt ({'BDF2' if bdf2 else 'Euler'}): {ratio:.2f}x")
        assert ratio > minimum_ratio
    assert errors[False][-1] < 2e-2 and errors[True][-1] < 1e-3


if __name__ == "__main__":
    main()
