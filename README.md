# propfoam

**A GPU CFD runner for OpenFOAM cases, with in-situ propeller acoustics.**

![CUDA](https://img.shields.io/badge/CUDA-76B900?logo=nvidia&logoColor=white)
![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&logoColor=white)
![OpenFOAM](https://img.shields.io/badge/OpenFOAM-cases-1f6feb)

- Steady and transient solvers
- Sliding-mesh rotation and MRF
- `potentialFoam` initialisation with MRF
- FP64 AMGX pressure solve by default, with native alternatives
- In-situ Farassat 1A noise prediction at any number of observers

## Contents

- [Quick start](#quick-start)
- [Pressure backends](#pressure-backends)
- [Fastest settings](#fastest-settings)
- [Potential flow initialisation](#potential-flow-initialisation)
- [Acoustics](#acoustics-farassat-1a)
- [Performance and accuracy](#performance-and-accuracy)
- [Notes](#notes)

## Quick start

### 1. Dependencies

- **CUDA toolkit**, including the BLAS/solver libraries. The Makefile looks in `/usr/local/cuda`; override with `make CUDA=/path`.
- **CMake** 3.24 or newer, to build AMGX. Override with `make CMAKE=/path/to/cmake`.
- **AMGX** is a submodule in `third_party/AMGX`, pinned to the commit propfoam is tested with:

  ```bash
  git submodule update --init
  ```

### 2. Build

```bash
make amgx
```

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

`gfrun` leaves an empty `case.foam` in the case directory; open it in ParaView.

### Where the fields go

Logs and forces always go to `CASE/gf`. The final fields are written to `CASE/<time>` (`CASE/<iteration>` for a steady run), and the intermediate time directories of a transient run to `CASE/gf/<time>`. To write the time directories elsewhere:

```bash
build/gfrun CASE --fields-dir /scratch/myrun
```

This writes `DIR/<time>` at every write time and at the end of a transient run, and `DIR/<iteration>` at the end of a steady run. `DIR` is created if needed, with links to the case's `constant` and `system`, so `DIR/case.foam` opens in ParaView and `build/gfrun DIR --start TIME` restarts from it. The links stop working if the case is moved or deleted. Use a different directory for each run: fields of the same time are overwritten.

## Pressure backends

Momentum and turbulence use the native FP64 implementations, except with [`-fastest`](#fastest-settings). The pressure solver is selectable:

| Option | Pressure solver |
| --- | --- |
| *(default)* or `--p-backend amgx` | FP64 AMGX: PCG with classical AMG and Chebyshev smoothing |
| `--p-backend exact` | Native DICGaussSeidel smoothing, for exact OpenFOAM regression work |
| `--p-backend chebyshev` | Native Jacobi-Chebyshev, degree 3, spectral ratio 10 (override with `--cheby-degree`, `--cheby-ratio`) |
| `--p-backend native` | The case's own solver dictionary |

- `--amgx-config PATH` replaces the bundled [`configs/amgx_pressure_fp64.json`](configs/amgx_pressure_fp64.json).
- `--p-precision 64|32|16|8` sets the precision of the matrix coefficients in the Chebyshev V-cycle (default 64). With 32, 16 or 8 the V-cycle's vectors are FP32. 8 bits are a 4-bit exponent and a 4-bit mantissa (3% accuracy), meant for use inside conjugate gradients (`pressureCG on`). The V-cycle only computes a correction: the pressure, its residual and the convergence test stay FP64.
- AMGX options and native smoother controls cannot be mixed. `--p-smoother Chebyshev` selects the native backend.
- The case's pressure tolerances, maximum iterations, boundary contributions and previous pressure initial guess are preserved.
- Every AMGX solution is measured against the true FP64 OpenFOAM residual and original `normFactor`. By default a missed criterion prints one warning and the run continues; `--strict-pressure` makes it an error. Non-finite residuals are always an error.

## Fastest settings

```bash
build/gfrun CASE -fastest
build/gfrun CASE -fp64
build/gfrun CASE --settings FILE
```

The precision of each step and the solver choices that go with it are read from a file: [`configs/fastest`](configs/fastest), [`configs/fp64`](configs/fp64) or your own. `-fp64` computes everything in FP64, like a run without any of these options. To try other combinations, copy `configs/fastest` and change it.

| Entries | Choices |
| --- | --- |
| `momentumAssembly`, `pressureAssembly`, `turbulenceAssembly` | 64, 32 |
| `momentumSweeps`, `turbulenceSweeps` (Gauss-Seidel) | 64, 32 |
| `pressureMatrix` (for the solver's residual) | 64, 32 |
| `pressureVcycle` | 64, 32, 16, 8 |
| `pressureCGVectors` | 64, 32 |
| `pressureCG`, `pressureGuess`, `pressureCoarseSweeps`, `pressureSolver`, `sweeps` | Solver choices, explained in the file |

`steady`, `transient` and `moving` blocks replace entries for one kind of run. Options on the command line win over the file. Unknown entries and combinations that cannot work are errors. IDDES always uses FP64 assembly.

Moving meshes use the same settings as other transient runs. The multigrid levels are built once, without the sliding interface, and the couplings across it are updated at every step. On a 2.7M-cell propeller with a sliding interface (0.5 degrees per step, 3 outer and 2 pressure correctors, GPU shared with other jobs), `-fastest` took 0.45 s per step, against 2.2 s with AMGX and FP64 assembly. With tight tolerances the two agree to 1e-6 in thrust. At a high Courant number, check the `Final` tolerance of `U`: on a 6.6M-cell mesh at Courant numbers above 1000, `1e-7` was too loose for a reproducible start-up in FP64 as well, and `1e-9` was enough.

The equations, schemes, boundary conditions and convergence criteria are those of the case. Fields, fluxes, matrix diagonals and the residual each solve starts from are always FP64. Steady results differ from the FP64 path by rounding. Transient results also differ within the solver tolerances, because the pressure solver is another one and stops at a different point. With tight tolerances and fixed sweep counts the two paths agreed to 6e-7 in thrust. Use `-fp64` for OpenFOAM regression work.

Run time, 2,668,414 cells, RTX PRO 4500 Blackwell, otherwise idle GPU, median of 60 iterations or steps (30 for transient `gfrun -fp64`):

| Settings | Steady iteration | Transient step |
| --- | ---: | ---: |
| `gfrun -fp64` (AMGX) | 210 ms | 327 ms |
| `gfrun -fp64 --coloured --p-backend chebyshev` | 140 ms | 348 ms |
| `-fastest` | 40 ms | 84 ms |

Steady: 3 pressure solves per iteration. Transient: Euler, time step 1e-6 s, 1 outer corrector, 2 pressure correctors, 1 non-orthogonal corrector.

## Potential flow initialisation

`--potential` starts a steady run from potential flow with MRF, as OpenFOAM v2512 `potentialFoam` computes it:

```bash
build/gfrun CASE --potential
```

The potential flow is solved from the fields of the start time and written to `CASE/gf/potential`; the run reads `U` from there. Unlike `potentialFoam`, it does not overwrite `U` in the start time directory. A `phi` in the start time directory is not used.

| Option | Meaning |
| --- | --- |
| `--potential-ubcs` | Evaluate the `U` boundary conditions before solving (`potentialFoam -initialiseUBCs`). |
| `--potential-p` | Also solve the Euler pressure and start from it (`-writep`). |
| `--potential-phi` | Also write the flux and the velocity potential (`-writephi -writePhi`); the run starts from this flux. |
| `--potential-backend amgx\|native` | AMGX (default), or the case's own solver as OpenFOAM runs it. |

Each of these options implies `--potential`.

### Case setup

- `fvSolution`: a `solvers/Phi` entry, and optionally `potentialFlow { nNonOrthogonalCorrectors N; }`. Without a `Phi` entry, `potentialFoam` stops; `--potential` uses the `p` entry with `relTol 0` and says so.
- `--potential-p` needs `divSchemes/div(div(phi,U)) Gauss linear;`, as in OpenFOAM.
- MRF: any number of zones, with `nonRotatingPatches` and constant `omega`.
- Boundary conditions for `U`: `fixedValue`, `noSlip`, `movingWallVelocity`, `zeroGradient`, `inletOutlet`, `pressureInletOutletVelocity`, `calculated`. For `p`: `fixedValue`, `zeroGradient`, `totalPressure`, `inletOutlet`, `calculated`.
- Not supported: parallel runs, `-region`, `-withFunctionObjects`. `PhiRefPoint` / `pRefPoint` take the cell with the nearest centre.
- Fields are written in ASCII.

### Agreement with OpenFOAM

On 10,368-cell MRF cases covering the boundary conditions above, `-initialiseUBCs`, `-writep`, a closed domain and least-squares gradients, `--potential-backend native` matched `U`, `Phi`, `p` and `phi` of `potentialFoam` to a relative 5e-14 or better. On a 529,316-cell propeller case it matched to 1e-12 at the case's own tolerances.

AMGX stops at a different iterate than GAMG. At loose tolerances (`1e-7`, `relTol 0.01`) `U` on the propeller case differed by up to 0.7% of its maximum; with both converged to `1e-10` the difference was 2e-8.

## Turbulence and transition models

| `constant/turbulenceProperties` | Model |
| --- | --- |
| `simulationType RAS; RASModel kOmegaSST;` | SST, OpenFOAM v2512 `kOmegaSST` (no `gammaInt` field or scheme needed) |
| `simulationType RAS; RASModel kOmegaSSTGamma;` | SST with the one-equation intermittency model (Menter et al. 2015) |
| `simulationType RAS; RASModel SpalartAllmarasSALSA;` | Strain-adaptive linear Spalart-Allmaras (Rung et al. 2003), in the formulation of [OF_SA_SALSA](https://github.com/JanisGeise/OF_SA_SALSA). Fully turbulent, not a transition model. Needs `nuTilda` and `nut`, `div(phi,nuTilda)`, a `nuTilda` solver. Steady and transient RAS; FP64 assembly only |
| `simulationType RAS; RASModel SpalartAllmaras;` | OpenFOAM v2512 `SpalartAllmaras` (the SALSA switches below off, `Cb2 0.622`) |
| `simulationType LES; LESModel kOmegaSSTGammaIDDES;` | The same transition model in SST-IDDES (transient only) |

```
simulationType  LES;
LES
{
    LESModel        kOmegaSSTGammaIDDES;
    delta           IDDESDelta;
    turbulence      on;
    IDDESDeltaCoeffs { hmax maxDeltaxyz; }          // optional: Cw, deltaCoeff
    // kOmegaSSTGammaIDDESCoeffs { ... }             // SST, gamma and IDDES coefficients, OpenFOAM names
}
```

The fields are those of the RAS model (`k`, `omega`, `nut`, `gammaInt`), so a RAS result can be used as the initial condition. Written fields also include `fdTilda` (1: RANS, 0: LES) and `IDDESDelta`.

**Formulation.** OpenFOAM v2512 `kOmegaSSTIDDES` with `IDDESDelta`. The k production is `gammaInt*Pk + Pk_lim` and the k dissipation is `max(gammaInt, 0.1)*k^1.5/lTilde`. `useSigma` is not supported.

**Reference.** The same model was built as an OpenFOAM library for comparison (the library and the test-case generator are not part of this repository). On a 10,368-cell sliding-mesh case, fields agree to about 1e-8 relative in the default setup. One difference is deliberate: OpenFOAM v2512 gives cells with a wall face the wall normal of an unrelated face, which changes `delta` there. It matters only where such cells are not in RANS mode (up to 0.3% in `k` in one test).

**Before using it for LES.** `div(phi,U)` supports `linearUpwind`, which is dissipative for resolved turbulence, and the less dissipative `LUST` (`bounded Gauss LUST grad(U)`, 75% linear and 25% linear-upwind). The model has been checked against OpenFOAM, not validated against experiment or DNS.

**SpalartAllmarasSALSA.** One transported variable, `nuTilda`, with `nut = nuTilda fv1`; `k`, `omega` and `gammaInt` are not read or written. Options, in `RAS {}` or `SpalartAllmarasSALSACoeffs {}` (defaults as in OF_SA_SALSA):

| Entry | Default | Meaning |
|---|---|---|
| `useSmod` | `true` | Production from the strain rate `S* (1/chi + fv1)` instead of the vorticity `Stilda` |
| `useRmod` | `true` | Edwards' `r = min(1.6 tanh(0.7 Psi / Shat), 10)` in `fw` |
| `useGamma` | `true` | `Cb1` and `Cw1` scaled by `sqrt(min(1.25, max(gamma, 0.75)))`, the strain adaptation |
| `Cb2` | `0` | `0.622` in `SpalartAllmaras` (the explicit `Cb2/sigma |grad nuTilda|^2` term) |
| `ft2`, `rhoInf`, `sigmaNut`, `kappa`, `Cb1`, `Cw2`, `Cw3`, `Cv1`, `Cs`, `Ct3`, `Ct4` | as OpenFOAM, `rhoInf 1` | `rhoInf` only enters `useRmod` (the solver is incompressible, so `rho = 1`) |

The diffusion is the standard `(nuTilda + nu)/sigma`, as in OF_SA_SALSA, not the original SALSA `nu + nuTilda/sigma`. The wall distance is the `meshWave` distance, `nuTilda` is `fixedValue 0` on walls, and `nut` takes `nutLowReWallFunction` or `nutUSpaldingWallFunction`. With `SpalartAllmaras` (all three switches off, `Cb2 0.622`), a 34k-cell flat plate agrees with v2512 `simpleFoam` in the skin friction to the digits compared (3000 iterations, `Cb2 0` in both because of the divergence below). SALSA itself has no OpenFOAM reference here. With `Cb2 0.622` and `nuTilda` 3 nu at the inlet, both codes diverged on that plate.

### Wall boundary conditions

- `U`: `fixedValue`, `noSlip`, `movingWallVelocity`, `MRFnoSlip`.
- `p`: `zeroGradient`; `fixedFluxPressure` and `fixedFluxExtrapolatedPressure` where `U` is fixed.
- `k`: `kLowReWallFunction`. `nut`: `nutLowReWallFunction`, `nutUSpaldingWallFunction`.
- `omega`: `omegaWallFunction`, binomial blending as in v2512, or `blended yes` for the OpenFOAM 13 form.

With `kOmegaSST`, `nutUSpaldingWallFunction` and `fixedFluxExtrapolatedPressure` on a 10k-cell MRF case, fields and forces matched v2512 `simpleFoam` to 1e-10 or better over 10 iterations with tightly solved linear systems. The OpenFOAM 13 `blended` form has not been compared with OpenFOAM 13.

## Forces

The patches are those of the `forces` function objects in `system/controlDict` (names or regular expressions), with their `rhoInf` and `CofR`. Without one, the walls in the rotating zone are used. `--force-patch NAME`, repeatable, overrides both.

Dictionaries may use `#include "file"` and `$variable`.

## Half-domain periodicity

A rotor with 180-degree symmetry can be run on half its domain. Name the two patches on the cutting plane in
`system/createNonConformalCouplesDict`, as for OpenFOAM's `createNonConformalCouples`:

```
nonConformalCouples
{
    periodic180
    {
        patches         (periodicA periodicB);
        transform       rotational;
        rotationAxis    (0 0 1);
        rotationCentre  (0 0 0);
        rotationAngle   180;
    }
}
```

- The patches are of type `patch`. If they match face for face under the rotation they may have any shape, such as the warped surface between the two blade sectors of a symmetric mesh; otherwise they lie in one plane through the axis and need not match. Their entries in the field files are `zeroGradient`; `gfrun` takes no values from them.
- The axis must be a coordinate axis and equal to the MRF axis. Steady and transient MRF work; moving meshes do not.
- `forces.csv` holds the simulated half. Axial force and moment of the rotor are twice it, and `gfrun` prints them at the end.
- Acoustics includes both halves of the surface.
- A mesh already processed by `createNonConformalCouples` is accepted; its empty `nonConformal*` patches are ignored.

## Acoustics (Farassat 1A)

`gfrun` can predict observer noise while it runs. It uses impermeable F1A on a wall patch, including the surface-normal-rate term `p dn/dt` of "Modified Formulation 1A" ([arXiv:2606.07081](https://arxiv.org/abs/2606.07081), Eq. 11): the whole vector `p n` is differentiated in time.

```bash
build/gfrun CASE --acoustic-freq 20000 --observer 1.88 0 0 --observer 0 1.88 0
```

Output goes to `OUT/acoustics.csv`: `time_s`, then thickness, loading and total pressure [Pa] per observer.

| Option | Meaning |
| --- | --- |
| `--acoustic-freq HZ` | Sampling frequency. Transient runs sample every `round(1/(HZ*deltaT))` steps. |
| `--observer X Y Z` | Observer position [m]; repeat for more. |
| `--acoustic-patch NAME` | Wall patch, repeatable (default: the force patches). |
| `--sound-speed C` | Default 343. |
| `--acoustic-revs N` | Steady MRF only: revolutions of signal to record (default 4). |
| `--acoustic-write-every N` | Transient: append finished samples to the CSV every N samples (default 50). |
| `--acoustic-bdf2` | Second-order source derivative (default: backward Euler). |
| `--acoustic-dump` | Also write sampled surface data to `OUT/acoustic_surface/`. |
| `--no-acoustics` | Steady MRF runs predict noise by default: 100 observers on the half sphere of radius 1.88 m about the MRF origin, on the x >= 0 side, at 20 kHz. This option turns that off; any `--observer` or `--acoustic-freq` replaces the defaults. |

`gfrun` also writes `OUT/acoustics_levels.csv` and `.vtp` (OASPL and thickness/loading OSPL per observer, dB re 20 µPa) and, for steady MRF runs, a ParaView time series `OUT/acoustics_paraview/acoustics.pvd` (`--acoustic-vtk` / `--no-acoustic-vtk` override). Levels use the fluctuating pressure over the whole record: the steady near-field offset of a steady load is not sound and is removed. The observers are points; in ParaView apply Delaunay 3D and Extract Surface to see them as a surface.

### Source motion

| Case type | Treatment |
| --- | --- |
| Moving mesh | Positions, normals and areas from the current mesh; velocity `omega x r` |
| Steady MRF | After the solve, the final blade pressure is rotated at the MRF rate |
| Transient MRF | The same rotation applied to the pressure of each sample |

### Behaviour to expect

- Delays are the physical `r/c`, so observer samples before the first arrival are zero. In transient runs the signal is complete only after the largest delay has passed (printed at startup).
- GPU memory is bounded: only observer samples within the largest delay (plus one write interval) are held.
- Acoustic history is not carried over a restart.

## Performance and accuracy

Every combination of pressure backend, sweep order and precision, run for 50 iterations from the same converged solution.

| | |
| --- | --- |
| Case | Two-bladed propeller, diameter 0.254 m, 6542 rpm. Steady SIMPLEC, frozen-rotor MRF, `kOmegaSSTGamma`, 2 non-orthogonal correctors. Half domain, 2,668,414 cells |
| Start | Iteration 5000 of a run with Chebyshev pressure and coloured sweeps |
| GPU | NVIDIA RTX A4000, 16 GB (driver 582.16, CUDA 13.0, WSL2 Ubuntu 22.04) |

The three choices:

- **Pressure:** `amgx`, `exact` or `chebyshev`, see [Pressure backends](#pressure-backends).
- **Sweeps:** the order of the Gauss-Seidel sweeps of momentum and turbulence, and of the DIC sweeps: OpenFOAM's cell order, or `--coloured`.
- **Precision:** FP64, or that of [`-fastest`](#fastest-settings). FP32 sweeps need coloured sweeps, so with OpenFOAM order the sweeps stay FP64. The 16-bit V-cycle applies to Chebyshev only.

### Summary

| Pressure | Sweeps | FP64 [ms/it] | fastest [ms/it] | $C_T$ | $C_Q$ |
| --- | --- | ---: | ---: | ---: | ---: |
| AMGX | OpenFOAM order | 484 | 307 | 0.11005 | 0.007936 |
| AMGX | coloured | 494 | 252 | 0.11002 | 0.007930 |
| Exact | OpenFOAM order | 1630 | 1454 | 0.11005 | 0.007937 |
| Exact | coloured | 629 | 390 | 0.11004 | 0.007935 |
| Chebyshev | OpenFOAM order | 422 | 177 | 0.11008 | 0.007943 |
| Chebyshev | coloured | 408 | **117** | 0.11004 | 0.007936 |

- Times are the median per iteration over iterations 11-50, one run each, without setup.
- $C_T = T/(\rho n^2 D^4)$ and $C_Q = Q/(\rho n^2 D^5)$ for the full rotor, averaged over the 50 iterations. The same value is obtained with FP64 and with fastest at the digits shown.

### Thrust and torque

The plots show four of the twelve runs: exact pressure with OpenFOAM-order sweeps in FP64 and fastest, and AMGX and Chebyshev with coloured sweeps in fastest. Numbers quoted for all twelve runs are from the full set.


![Thrust and torque coefficients against iteration](validation/figures/coefficients.png)

- FP64 and fastest lie on top of each other: at every iteration, thrust and torque differ by less than 1 part in a million for the same backend and sweep order.
- Pressure backend and sweep order change the path slightly. Across all twelve runs the largest spread at any one iteration is 0.16% in thrust and 0.34% in torque, less than the oscillation of a single run over the same 50 iterations (0.6% and 1.2%).

### Residuals

![Initial residuals against iteration](validation/figures/residuals.png)

Initial residuals of each iteration, unsmoothed. Precision has no visible effect. The momentum and k residuals follow the sweep order and are nearly independent of the pressure backend; the p and ω residuals also depend on the pressure backend.

### Noise

![Overall sound pressure level against elevation](validation/figures/noise.png)

Overall sound pressure level at 1.88 m, computed by `gfrun` from the blade pressure at iteration 5050. Elevation is measured from the rotor plane, positive towards +z; the axis (±90°), where steady loading radiates nothing, is not plotted.

All twelve runs agree within 0.03 dB. FP64 and fastest agree within 0.00001 dB for the same backend and sweep order.

### Reproduce

`CASE` is a steady MRF case solved to iteration 5000, with its rotor axis along z. It is not modified.

```bash
python3 validation/run.py CASE
```

```bash
python3 validation/plot.py
```

The logs, settings, forces and noise levels of the runs above are in [`validation/results`](validation/results); `run.py` skips combinations that are already there, so move that directory away to run them again. `plot.py` needs matplotlib and [SciencePlots](https://github.com/garrettj403/SciencePlots) (`pip install SciencePlots`), and has the rotor speed and diameter of this case.

### AMGX accuracy

Tightly converged identical pressure systems, solved by AMGX and natively, agreed within 1.2e-7 relative L2.

## Notes

- The default AMGX configuration is located relative to the executable's build directory, so the working directory does not matter.
- CUDA and AMGX library paths are embedded at build time, so `LD_LIBRARY_PATH` is not needed. To relocate, copy the executable with its configuration and libraries, or rebuild.
- Transient runs use relaxation factor 1 for `U`, `k`, `omega` and `gammaInt` in the final outer corrector unless the case sets `UFinal` etc. Factor 1 does not under-relax, but it makes the matrix diagonally dominant; without it `gammaInt` could diverge at large time steps. `0` switches it off.
- Matrix and hierarchy structure are reused. Coefficients and coarse operators are refreshed once per outer iteration, and the setup is reused across unchanged-matrix non-orthogonal corrections.
- Whole-iteration CUDA graph capture is disabled for the synchronous AMGX backend; native backends keep it.
- FP32 AMGX is experimental (`make build/gfrun_amgx_fp32`). It was slower than FP64 in this configuration. It met normal stopping criteria in the 50-step trial, but failed two of three identical-matrix tests with `relTol` disabled and absolute tolerance 1e-7.

## License

propfoam is licensed under the [GNU General Public License v3.0 or later](LICENSE). AMGX, included as a submodule, is licensed by NVIDIA under BSD-3-Clause.
