GPU CFD runner
==============

The standard build/gfrun now uses FP64 AMGX for the pressure equations. Momentum and turbulence retain the native FP64 implementations. The bundled configuration, configs/amgx_pressure_fp64.json, uses PCG with classical AMG and Chebyshev smoothing. Original case pressure tolerances, maximum iterations, boundary contributions, and the previous pressure initial guess are preserved. Each returned pressure solution is checked with the true FP64 OpenFOAM residual and the original normFactor. A missed criterion is an error; there is no silent fallback.

Build from the directory above gpufoam:
    make -C gpufoam build/gfrun

Run:
    gpufoam/build/gfrun CASE --iters 50 --fixed-iters

Explicit alternatives:
    gpufoam/build/gfrun CASE --p-backend exact
    gpufoam/build/gfrun CASE --p-backend chebyshev
    gpufoam/build/gfrun CASE --amgx-config PATH_TO_JSON

--p-backend exact selects native DICGaussSeidel pressure smoothing. --p-backend chebyshev selects native Jacobi-Chebyshev degree 3, spectral ratio 10; --cheby-degree and --cheby-ratio override those values. Existing explicit --p-smoother Chebyshev experiments continue to select the native backend. AMGX options and native smoother controls cannot be mixed. The native backend also accepts --p-backend native to use the case's solver dictionary directly.

For exact OpenFOAM regression work, build/gfrun_exact keeps the original native runner without an AMGX library dependency:
    make -C gpufoam build/gfrun_exact
    gpufoam/build/gfrun_exact CASE --iters 50 --fixed-iters

The default AMGX configuration is located relative to the executable's build directory, so the process working directory does not matter. CUDA and AMGX library locations are embedded at build time; LD_LIBRARY_PATH is not required for the project build. Copy the executable together with its configuration and libraries or rebuild for a relocated installation.

Matrix structure and hierarchy structure are reused. Numeric coefficients and coarse operators are refreshed once per outer iteration; the setup is reused across unchanged-matrix nonorthogonal corrections. Whole-iteration CUDA capture is disabled for the synchronous AMGX backend. Native alternatives retain graph capture.

Measured shared-GPU 50-step timings on the 529,316-cell ser050 case: native exact DIC about 40.4 s; FP64 AMGX about 13.6 s; native Jacobi-Chebyshev about 4.9 s. These are timing experiments on unconverged iterates. AMGX is faster than the exact GPU algorithm, but it is not numerically identical to native OpenFOAM or its exact GPU twin. Tightly converged identical pressure systems agreed within 1.2e-7 relative L2. At step50, AMGX versus native Chebyshev differed by 0.42% thrust, 0.64% torque, 1.97% velocity-field relative L2, and 6.17% k-field relative L2. These numbers do not establish equal converged flow.

FP32 AMGX remains an experimental explicit build/gfrun_amgx_fp32 target. It was slower than FP64 in this configuration and is not the default. It met normal relative/absolute stopping criteria in the 50-step CFD trial, but failed two of three identical-matrix tests with relTol disabled and absolute tolerance 1e-7. See prof/amgx_fp32_20261209/.

AMGX source is in third_party/AMGX, pinned by prof/amgx_20261209/build_info.json. Building AMGX requires CMake, the project CUDA toolkit and CUDA BLAS/solver dependencies. Existing library: third_party/AMGX/build/libamgxsh.so. Reference timings, configuration and commands are in prof/amgx_20261209/ and prof/amgx_fp32_20261209/.

For every new OpenFOAM case, renumberMesh must run before decomposition and the solver. Preserve mesh/field consistency and copy shared meshes before renumbering. This default-backend change creates no case or mesh and does not change active reference runs.

Acoustics (Farassat 1A)
-----------------------

gfrun can predict observer noise while it runs. Impermeable F1A on a wall patch, a CUDA port of a Python F1A solver, including the surface-normal-rate term p dn/dt of the "Modified Formulation 1A" (arXiv:2606.07081, Eq. 11): the whole vector p n is differentiated in time.

    build/gfrun CASE ... --acoustic-freq 20000 --observer 1.88 0 0 --observer 0 1.88 0

Output: OUT/acoustics.csv (time_s, then thickness, loading, total pressure [Pa] per observer).

    --acoustic-freq HZ         sampling frequency. Transient runs sample every round(1/(HZ*deltaT)) steps.
    --observer X Y Z           repeat for more observers [m]
    --acoustic-patch NAME      wall patch, repeatable (default: the force patch, blade)
    --sound-speed C            default 343
    --acoustic-revs N          steady MRF only: revolutions of signal to record (default 4)
    --acoustic-write-every N   transient: append finished samples to the CSV every N samples (default 50)
    --acoustic-bdf2            second-order source derivative (default: backward Euler, as the Python reference)
    --acoustic-dump            also write the sampled surface data to OUT/acoustic_surface/

Source motion follows the case. Moving mesh: positions, normals and areas from the current mesh, velocity omega x r. Steady MRF: after the solve, the final blade pressure is rotated at the MRF rate. Transient MRF: the same rotation applied to the pressure of each sample. No rotation (transient): fixed-surface formulation.

Delays are the physical r/c, so observer samples earlier than the first arrival are zero; in transient runs the signal is complete only after the largest delay has passed (printed at startup). Very first samples include the startup derivative, as in the Python reference. GPU memory is bounded: only observer samples within the largest delay (plus one write interval) are held; apart from that, per-face state and 40 bytes per planned sample of time tables. An acoustic history is not carried over a restart.

Offline, on any Python reference solver object (same results as solver.predict):

    make build/libgff1a.so
    import gff1a                      # tools/gff1a.py
    result = gff1a.predict(solver, observers)

Offline covers permeable surfaces too; in-situ is impermeable only.

Tests: make test_acoustics
