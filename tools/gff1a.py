"""GPU Farassat 1A: drop-in replacement for ``F1ASolver.predict``.

    import gff1a
    solver = F1ASolver.from_npz(...)            # or any other reference F1A solver
    result = gff1a.predict(solver, observers)   # same arguments and F1AResult as solver.predict

Reading, validation and configuration come from the Python reference package; the acoustics run in the CUDA kernels of
gpufoam/src/f1a.cu. Build them with ``make -C gpufoam build/libgff1a.so``. Run with a Python that has that
package installed. The solver's ``device`` only decides where the result tensors end up, so a CPU
solver (the default) is fine.
"""

from __future__ import annotations

import ctypes as C
import os
from pathlib import Path

import torch
from foamacoustics.io.surface import iter_surface_chunks
from foamacoustics.utils.validation import positive_int

_LIBRARY = Path(__file__).resolve().parents[1] / "build" / "libgff1a.so"


class _Config(C.Structure):
    _fields_ = [
        (name, C.c_int)
        for name in (
            "use_float", "permeable", "moving", "uniform", "adjust_time_step",
            "rigid_rotation", "has_response_delay", "faces", "observers", "times",
            "block_capacity", "window",
        )
    ] + [
        ("density", C.c_double),
        ("sound_speed", C.c_double),
        ("response_delay", C.c_double),
        ("omega", C.c_double * 3),
        ("rotation_center", C.c_double * 3),
        ("rotation_reference_time", C.c_double),
        ("uniform_spacing", C.c_double),
        ("uniform_epsilon", C.c_double),
    ]  # fmt: skip


def _load() -> C.CDLL:
    path = Path(os.environ.get("GFF1A_LIBRARY", _LIBRARY))
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run `make -C gpufoam build/libgff1a.so`.")
    lib = C.CDLL(str(path))
    ptr = C.c_void_p
    lib.f1a_create.restype = ptr
    lib.f1a_create.argtypes = [C.POINTER(_Config), ptr, ptr, ptr, ptr, ptr, ptr]
    lib.f1a_frame_extrema.argtypes = [ptr, C.c_int, ptr]
    lib.f1a_push.argtypes = [ptr, C.c_int] + [ptr] * 7
    lib.f1a_finish.argtypes = [ptr, ptr, ptr, ptr]
    lib.f1a_destroy.argtypes = [ptr]
    lib.f1a_destroy.restype = None
    lib.f1a_last_error.restype = C.c_char_p
    return lib


_lib: C.CDLL | None = None


def predict(
    solver,
    observer_m,
    *,
    workers: int = 1,
    invalid_time_policy="error",
    progress_callback=None,
    progress_every: int = 1,
    remove_mean: bool = False,
    algorithm="auto",
    block_size: int = 256,
):
    """Evaluate ``solver`` at one or more observers on the GPU.

    ``block_size`` is the number of source frames per GPU launch (speed only).
    """
    global _lib
    if _lib is None:
        _lib = _load()
    lib = _lib
    workers = positive_int(workers, "workers")
    progress_every = positive_int(progress_every, "progress_every")
    block_size = positive_int(block_size, "block_size")
    observers = solver._to_torch(observer_m)
    single = observers.ndim == 1
    if single:
        observers = observers[None, :]
    observers = solver._validated_observers(observers)
    resolved, spacing = solver._resolve_algorithm(algorithm)

    dtype = solver.torch_dtype
    faces, count, times = solver.panel_count, observers.shape[0], len(solver.series)
    block_size = min(block_size, times)
    rigid = solver.moving_surface and solver._omega_rad_s is not None

    def host(tensor):
        return tensor.detach().to(device="cpu", dtype=dtype).contiguous()

    def address(tensor):
        return None if tensor is None else C.c_void_p(tensor.data_ptr())

    def verify(status):
        if status:
            raise ValueError(lib.f1a_last_error().decode())

    config = _Config(
        use_float=dtype == torch.float32,
        permeable=solver.permeable,
        moving=solver.moving_surface,
        uniform=resolved == "uniform",
        adjust_time_step=solver.adjust_time_step,
        rigid_rotation=rigid,
        has_response_delay=solver.response_delay_s is not None,
        faces=faces,
        observers=count,
        times=times,
        block_capacity=block_size,
        density=solver.density_kg_m3,
        sound_speed=solver.sound_speed_m_s,
        response_delay=solver.response_delay_s or 0.0,
    )
    if rigid:
        config.omega = (C.c_double * 3)(*solver._omega_rad_s.tolist())
        config.rotation_center = (C.c_double * 3)(*solver._rotation_center_m.tolist())
        config.rotation_reference_time = solver._rotation_reference_time_s
    if resolved == "uniform":
        config.uniform_spacing = spacing
        config.uniform_epsilon = float(solver._solver_delta_t_s[0]) * 1.0e-6

    setup = [
        host(solver._face_centers_m),
        host(solver._face_normals),
        host(solver._face_areas_m2),
        host(solver._absolute_times_s),
        host(solver._query_times_s),
        host(observers),
    ]
    state = lib.f1a_create(C.byref(config), *(address(t) for t in setup))
    if not state:
        raise RuntimeError(lib.f1a_last_error().decode())

    def frame_geometry(chunk, name, shape, required=True):
        # shapes are checked here; finiteness, areas and normals are checked by the kernels
        value = getattr(chunk, name)
        if value is None:
            if required:
                raise ValueError(f"moving_surface=True without omega_rad_s requires {name} in every frame.")
            return None
        if value.shape != shape:
            raise ValueError(f"A moving chunk has an unexpected {name} shape.")
        return host(value)

    def chunks(**extra):
        expected = 0
        for chunk in iter_surface_chunks(
            solver.series,
            chunk_size=block_size,
            workers=workers,
            invalid_time_policy=invalid_time_policy,
            **extra,
        ):
            if chunk.start_index != expected:
                raise ValueError("Surface frames were not yielded in their original index order.")
            expected += chunk.frame_count
            yield chunk
        if expected != times:
            raise ValueError(f"Expected {times} source frames, received {expected}.")

    try:
        per_frame = solver.moving_surface and not rigid
        if per_frame:
            for chunk in chunks():
                centers = frame_geometry(chunk, "face_centers_m", (chunk.frame_count, faces, 3))
                verify(lib.f1a_frame_extrema(state, chunk.frame_count, address(centers)))

        for chunk in chunks(progress_callback=progress_callback, progress_every=progress_every):
            n = chunk.frame_count
            if chunk.pressure_pa.shape != (n, faces):
                raise ValueError("A surface chunk has an unexpected pressure shape.")
            pressure = host(chunk.pressure_pa)
            velocity = None
            if solver.permeable:
                if chunk.fluid_velocity_m_s is None:
                    raise ValueError("permeable=True requires fluid velocity in every source frame.")
                if chunk.fluid_velocity_m_s.shape != (n, faces, 3):
                    raise ValueError("A surface chunk has an unexpected fluid-velocity shape.")
                velocity = host(chunk.fluid_velocity_m_s)
            geometry = [None] * 5
            if per_frame:
                geometry = [
                    frame_geometry(chunk, "face_centers_m", (n, faces, 3)),
                    frame_geometry(chunk, "face_normals", (n, faces, 3)),
                    frame_geometry(chunk, "face_areas_m2", (n, faces), required=False),
                    frame_geometry(chunk, "surface_velocity_m_s", (n, faces, 3)),
                    frame_geometry(chunk, "surface_acceleration_m_s2", (n, faces, 3)),
                ]
            verify(
                lib.f1a_push(
                    state, n, address(pressure), address(velocity),
                    *(address(v) for v in geometry),
                )
            )  # fmt: skip

        thickness = torch.empty((count, times), dtype=dtype)
        loading = torch.empty((count, times), dtype=dtype)
        maximum_delay = torch.empty(count, dtype=dtype)
        verify(lib.f1a_finish(state, address(thickness), address(loading), address(maximum_delay)))
    finally:
        lib.f1a_destroy(state)

    maximum_delay = maximum_delay.to(solver.device)
    solver.maximum_delay_s = float(maximum_delay.max())
    result = solver._finalize_result(
        observers,
        thickness.to(solver.device),
        loading.to(solver.device),
        maximum_delay,
        sample_count=times,
        propagation_algorithm=resolved,
        remove_mean=remove_mean,
    )
    return result.for_observer(0) if single else result
