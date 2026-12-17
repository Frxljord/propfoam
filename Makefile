# gpufoam build. Set CUDA=... if the toolkit is elsewhere, on the command line or in an untracked local.mk.
-include local.mk
CUDA ?= /usr/local/cuda
NVCC := $(CUDA)/bin/nvcc
CXX ?= g++
CXXFLAGS := -O3 -std=c++20 -fopenmp -march=native -ffp-contract=off -Wall -Wno-unused-result
NVFLAGS := -O3 -std=c++20 -arch=native -Xcompiler "-fopenmp -march=native" -I$(CUDA)/include --expt-relaxed-constexpr --extended-lambda --fmad=false -Xcompiler -ffp-contract=off --default-stream per-thread
LDCUDA := -L$(CUDA)/lib -Xlinker -rpath=$(CUDA)/lib -lgomp
HOST_SRC := src/foam_io.cpp src/mesh.cpp src/periodic.cpp src/ncc.cpp src/mover.cpp src/case_dict.cpp src/case_config.cpp
HOST_OBJ := $(HOST_SRC:src/%.cpp=build/%.o)

all: build/test_mesh build/libgf.a build/gfrun

build/%.o: src/%.cpp src/*.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/test_mesh: tests/test_mesh.cpp $(HOST_OBJ)
	$(CXX) $(CXXFLAGS) $^ -o $@

CU_SRC := src/linsolve.cu src/ldu.cu src/fvops.cu src/ofsolvers.cu src/simple.cu src/simple_io.cu src/momentum.cu src/turbulence.cu src/salsa.cu src/fast.cu src/transient.cu src/potential.cu src/motion.cu src/gpumover.cu src/f1a.cu src/acoustics.cu
CU_OBJ := $(CU_SRC:src/%.cu=build/%.o)
build/%.o: src/%.cu src/*.cuh src/*.hpp src/*.h
	@mkdir -p build
	$(NVCC) $(NVFLAGS) -c $< -o $@

build/libgf.a: $(HOST_OBJ) $(CU_OBJ)
	ar rcs $@ $^

clean:
	rm -rf build

# tests and benchmarks of the native solvers. test_gpumover: device mover against the host mover on a
# sliding-mesh case (build/test_gpumover CASE)
NATIVE_TESTS := $(addprefix build/,test_twin test_solvers bench_ldu test_chebyshev test_pressure_chebyshev test_gpumover)
$(NATIVE_TESTS): build/%: tests/%.cu build/libgf.a
	$(NVCC) $(NVFLAGS) $< build/libgf.a -o $@ $(LDCUDA)

AMGX ?= $(CURDIR)/third_party/AMGX
# builds the AMGX submodule. Needs CMake 3.24 or newer; set CMAKE=... if it is not on the PATH
CMAKE ?= cmake
JOBS ?= $(shell nproc)
amgx:
	$(CMAKE) -S $(AMGX) -B $(AMGX)/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_NO_MPI=True -DCMAKE_DISABLE_FIND_PACKAGE_MPI=True -DCUDAToolkit_ROOT=$(CUDA) -DCMAKE_CUDA_COMPILER=$(NVCC) -DCMAKE_CUDA_ARCHITECTURES=native
	$(CMAKE) --build $(AMGX)/build --target amgxsh -j $(JOBS)
.PHONY: amgx
# Link CUDA dependencies directly: AMGX's build can contain an empty RUNPATH.
AMGX_LINK = $(LDCUDA) -L$(AMGX)/build -Xlinker -rpath=$(AMGX)/build -Xlinker --disable-new-dtags -lamgxsh -Xlinker --no-as-needed -lcublas -lcusparse -lcusolver
# the flow solver and its variants; DEFS selects the variant
GFRUN_AMGX := build/gfrun build/gfrun_amgx build/gfrun_amgx_fp32 build/gfrun_amgx_fp32_correction
build/gfrun_amgx_fp32: DEFS = -DGF_AMGX_FP32
build/gfrun_amgx_fp32_correction: DEFS = -DGF_AMGX_FP32 -DGF_AMGX_CORRECTION
build/bench_amgx_fp32: DEFS = -DGF_AMGX_FP32

$(GFRUN_AMGX): tests/gfrun.cu
build/bench_amgx build/bench_amgx_fp32: tests/bench_amgx.cu
build/gfrun: configs/amgx_pressure_fp64.json
$(GFRUN_AMGX): src/amgx_pressure.cuh tests/cli.hpp

$(GFRUN_AMGX) build/bench_amgx build/bench_amgx_fp32: build/libgf.a Makefile
	$(NVCC) $(NVFLAGS) $(DEFS) -I$(AMGX)/include $(filter tests/%.cu,$^) build/libgf.a -o $@ $(AMGX_LINK)

