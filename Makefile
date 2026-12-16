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

all: build/test_mesh build/libgf.a build/gfrun build/gfpotential

build/%.o: src/%.cpp src/*.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/test_mesh: tests/test_mesh.cpp $(HOST_OBJ)
	$(CXX) $(CXXFLAGS) $^ -o $@

CU_SRC := src/linsolve.cu src/ldu.cu src/fvops.cu src/ofsolvers.cu src/simple.cu src/simple_io.cu src/momentum.cu src/turbulence.cu src/fast.cu src/transient.cu src/potential.cu src/motion.cu src/gpumover.cu src/f1a.cu src/acoustics.cu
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

# the flow solver (gfrun) and the potentialFoam twin that initialises steady cases (gfpotential), with AMGX by
# default; the _exact builds use the native solvers only
build/gfrun_exact build/gfpotential_exact: build/%_exact: tests/%.cu tests/cli.hpp build/libgf.a Makefile
	$(NVCC) $(NVFLAGS) $< build/libgf.a -o $@ $(LDCUDA)

AMGX ?= $(CURDIR)/third_party/AMGX
# Link CUDA dependencies directly: AMGX's build can contain an empty RUNPATH.
AMGX_LINK = $(LDCUDA) -L$(AMGX)/build -Xlinker -rpath=$(AMGX)/build -Xlinker --disable-new-dtags -lamgxsh -Xlinker --no-as-needed -lcublas -lcusparse -lcusolver
# builds that link AMGX; DEFS selects the variant
GFRUN_AMGX := build/gfrun build/gfrun_amgx build/gfrun_amgx_fp32 build/gfrun_amgx_fp32_correction
$(GFRUN_AMGX): DEFS = -DGF_AMGX -DGF_DEFAULT_AMGX
build/gfrun_amgx_fp32: DEFS += -DGF_AMGX_FP32
build/gfrun_amgx_fp32_correction: DEFS += -DGF_AMGX_FP32 -DGF_AMGX_CORRECTION
build/gfpotential: DEFS = -DGF_AMGX
build/bench_amgx_fp32: DEFS = -DGF_AMGX_FP32

$(GFRUN_AMGX): tests/gfrun.cu
build/gfpotential: tests/gfpotential.cu
build/bench_amgx build/bench_amgx_fp32: tests/bench_amgx.cu
build/gfrun build/gfpotential: configs/amgx_pressure_fp64.json
$(GFRUN_AMGX) build/gfpotential: src/amgx_pressure.cuh tests/cli.hpp

$(GFRUN_AMGX) build/gfpotential build/bench_amgx build/bench_amgx_fp32: build/libgf.a Makefile
	$(NVCC) $(NVFLAGS) $(DEFS) -I$(AMGX)/include $(filter tests/%.cu,$^) build/libgf.a -o $@ $(AMGX_LINK)

build/test_amgx_cheby4: tests/test_amgx_cheby4.cpp Makefile
	$(CXX) $(CXXFLAGS) -Wno-deprecated-enum-enum-conversion -I$(AMGX)/include $< -o $@ $(AMGX_LINK)
