# propfoam

GPU CFD runner for OpenFOAM cases (steady and transient, sliding-mesh rotation, in-situ Farassat 1A acoustics).
Usage and options: [README.txt](README.txt).

## Dependencies

Not included in the repository:

- CUDA toolkit. The Makefile looks in `.venv` (pip `nvidia-cuda-nvcc`); override with `make CUDA=/path`.
- AMGX in `third_party/AMGX`, built as `third_party/AMGX/build/libamgxsh.so`:

      git clone https://github.com/NVIDIA/AMGX third_party/AMGX
      git -C third_party/AMGX checkout 91a8413ef267b1c32aff4014c02820e1c5897ac2

- Acoustics tests and `tools/gff1a.py` only: the Python reference F1A package.

## Build

    make build/gfrun
