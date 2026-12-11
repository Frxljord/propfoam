# propfoam

**A GPU CFD runner for OpenFOAM cases, with in-situ propeller acoustics.**

![CUDA](https://img.shields.io/badge/CUDA-76B900?logo=nvidia&logoColor=white)
![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&logoColor=white)
![OpenFOAM](https://img.shields.io/badge/OpenFOAM-cases-1f6feb)

- Steady and transient solvers
- Sliding-mesh rotation and MRF
- FP64 AMGX pressure solve by default, with native alternatives
- In-situ Farassat 1A noise prediction at any number of observers

## Contents

- [Quick start](#quick-start)
- [Pressure backends](#pressure-backends)
- [Acoustics](#acoustics-farassat-1a)
- [Performance and accuracy](#performance-and-accuracy)
- [Notes](#notes)

## Quick start

### 1. Dependencies

These are not included in the repository.

- **CUDA toolkit.** The Makefile looks in `.venv` (pip `nvidia-cuda-nvcc`); override with `make CUDA=/path`.
- **AMGX** in `third_party/AMGX`, built as `third_party/AMGX/build/libamgxsh.so`. Building it requires CMake, the CUDA toolkit and the CUDA BLAS/solver libraries.

  ```bash
  git clone https://github.com/NVIDIA/AMGX third_party/AMGX
  git -C third_party/AMGX checkout 91a8413ef267b1c32aff4014c02820e1c5897ac2
  ```

- **Python reference F1A package**, only for the acoustics tests and `tools/gff1a.py`.

### 2. Build

```bash
make build/gfrun
```

### 3. Run

> [!IMPORTANT]
> For every new OpenFOAM case, run `renumberMesh` before decomposition and the solver. Keep mesh and fields consistent, and copy shared meshes before renumbering.

```bash
build/gfrun CASE --iters 50 --fixed-iters
```

`build/gfrun --help` lists the options.

## Pressure backends

Momentum and turbulence always use the native FP64 implementations. The pressure solver is selectable:

| Option | Pressure solver |
| --- | --- |
| *(default)* or `--p-backend amgx` | FP64 AMGX: PCG with classical AMG and Chebyshev smoothing |
| `--p-backend exact` | Native DICGaussSeidel smoothing |
| `--p-backend chebyshev` | Native Jacobi-Chebyshev, degree 3, spectral ratio 10 (override with `--cheby-degree`, `--cheby-ratio`) |
| `--p-backend native` | The case's own solver dictionary |

- `--amgx-config PATH` replaces the bundled [`configs/amgx_pressure_fp64.json`](configs/amgx_pressure_fp64.json).
- AMGX options and native smoother controls cannot be mixed. `--p-smoother Chebyshev` selects the native backend.
- The case's pressure tolerances, maximum iterations, boundary contributions and previous pressure initial guess are preserved.
- Every AMGX solution is checked against the true FP64 OpenFOAM residual and original `normFactor`. A missed criterion is an error; there is no silent fallback.

### Without AMGX

`gfrun_exact` is the original native runner, for exact OpenFOAM regression work. It has no AMGX dependency.

```bash
make build/gfrun_exact
```

```bash
build/gfrun_exact CASE --iters 50 --fixed-iters
```

## Acoustics (Farassat 1A)

`gfrun` can predict observer noise while it runs. It uses impermeable F1A on a wall patch (a CUDA port of a Python F1A solver), including the surface-normal-rate term `p dn/dt` of "Modified Formulation 1A" ([arXiv:2606.07081](https://arxiv.org/abs/2606.07081), Eq. 11): the whole vector `p n` is differentiated in time.

```bash
build/gfrun CASE --acoustic-freq 20000 --observer 1.88 0 0 --observer 0 1.88 0
```

Output goes to `OUT/acoustics.csv`: `time_s`, then thickness, loading and total pressure [Pa] per observer.

| Option | Meaning |
| --- | --- |
| `--acoustic-freq HZ` | Sampling frequency. Transient runs sample every `round(1/(HZ*deltaT))` steps. |
| `--observer X Y Z` | Observer position [m]; repeat for more. |
| `--acoustic-patch NAME` | Wall patch, repeatable (default: the force patch, `blade`). |
| `--sound-speed C` | Default 343. |
| `--acoustic-revs N` | Steady MRF only: revolutions of signal to record (default 4). |
| `--acoustic-write-every N` | Transient: append finished samples to the CSV every N samples (default 50). |
| `--acoustic-bdf2` | Second-order source derivative (default: backward Euler, as the Python reference). |
| `--acoustic-dump` | Also write sampled surface data to `OUT/acoustic_surface/`. |

### Source motion

| Case type | Treatment |
| --- | --- |
| Moving mesh | Positions, normals and areas from the current mesh; velocity `omega x r` |
| Steady MRF | After the solve, the final blade pressure is rotated at the MRF rate |
| Transient MRF | The same rotation applied to the pressure of each sample |
| No rotation (transient) | Fixed-surface formulation |

### Behaviour to expect

- Delays are the physical `r/c`, so observer samples before the first arrival are zero. In transient runs the signal is complete only after the largest delay has passed (printed at startup).
- The very first samples include the startup derivative, as in the Python reference.
- GPU memory is bounded: only observer samples within the largest delay (plus one write interval) are held, in addition to per-face state and 40 bytes per planned sample of time tables.
- Acoustic history is not carried over a restart.

### Offline use

Works on any Python reference solver object, with the same results as `solver.predict`. Offline covers permeable surfaces too; in-situ is impermeable only.

```bash
make build/libgff1a.so
```

```python
import gff1a                      # tools/gff1a.py
result = gff1a.predict(solver, observers)
```

### Tests

```bash
make test_acoustics
```

## Performance and accuracy

50 steps on a 529,316-cell case (`ser050`), on a shared GPU:

| Pressure backend | Time |
| --- | --- |
| Native exact DIC | ~40.4 s |
| FP64 AMGX (default) | ~13.6 s |
| Native Jacobi-Chebyshev | ~4.9 s |

> [!NOTE]
> These are timings on **unconverged** iterates and do not establish equal converged flow.

AMGX is faster than the exact GPU algorithm but not numerically identical to native OpenFOAM or its exact GPU twin. Tightly converged identical pressure systems agreed within 1.2e-7 relative L2. At step 50, AMGX and native Chebyshev differed by:

| Quantity | Difference |
| --- | --- |
| Thrust | 0.42% |
| Torque | 0.64% |
| Velocity field (relative L2) | 1.97% |
| k field (relative L2) | 6.17% |

## Notes

- The default AMGX configuration is located relative to the executable's build directory, so the working directory does not matter.
- CUDA and AMGX library paths are embedded at build time, so `LD_LIBRARY_PATH` is not needed. To relocate, copy the executable with its configuration and libraries, or rebuild.
- Matrix and hierarchy structure are reused. Coefficients and coarse operators are refreshed once per outer iteration, and the setup is reused across unchanged-matrix non-orthogonal corrections.
- Whole-iteration CUDA graph capture is disabled for the synchronous AMGX backend; native backends keep it.
- FP32 AMGX is experimental (`make build/gfrun_amgx_fp32`). It was slower than FP64 in this configuration. It met normal stopping criteria in the 50-step trial, but failed two of three identical-matrix tests with `relTol` disabled and absolute tolerance 1e-7.
