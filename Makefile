# gpufoam build. Set CUDA=... if the toolkit is elsewhere, on the command line or in an untracked local.mk.
-include local.mk
CUDA ?= /usr/local/cuda
NVCC := $(CUDA)/bin/nvcc
CXX ?= g++
CXXFLAGS := -O3 -std=c++20 -fopenmp -march=native -ffp-contract=off -Wall -Wno-unused-result
NVFLAGS := -O3 -std=c++20 -arch=native -Xcompiler "-fopenmp -march=native" -I$(CUDA)/include --expt-relaxed-constexpr --extended-lambda --fmad=false -Xcompiler -ffp-contract=off --default-stream per-thread
LDCUDA := -L$(CUDA)/lib -Xlinker -rpath=$(CUDA)/lib -lgomp
HOST_SRC := src/foam_io.cpp src/mesh.cpp src/periodic.cpp src/ncc.cpp src/mover.cpp
HOST_OBJ := $(HOST_SRC:src/%.cpp=build/%.o)

all: build/test_mesh build/libgf.a build/gfrun build/gfpotential

build/%.o: src/%.cpp src/*.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/test_mesh: tests/test_mesh.cpp $(HOST_OBJ)
	$(CXX) $(CXXFLAGS) $^ -o $@

CU_SRC := src/linsolve.cu src/ldu.cu src/fvops.cu src/ofsolvers.cu src/simple.cu src/transient.cu src/potential.cu src/motion.cu src/gpumover.cu src/f1a.cu src/acoustics.cu
CU_OBJ := $(CU_SRC:src/%.cu=build/%.o)
build/%.o: src/%.cu src/*.cuh src/*.hpp src/*.h
	@mkdir -p build
	$(NVCC) $(NVFLAGS) -c $< -o $@

build/libgf.a: $(HOST_OBJ) $(CU_OBJ)
	ar rcs $@ $^

clean:
	rm -rf build

build/test_twin: tests/test_twin.cu build/libgf.a
	$(NVCC) $(NVFLAGS) $< build/libgf.a -o $@ $(LDCUDA)

build/gfrun: tests/gfrun.cu src/amgx_pressure.cuh configs/amgx_pressure_fp64.json build/libgf.a Makefile
	$(NVCC) $(NVFLAGS) -DGF_AMGX -DGF_DEFAULT_AMGX -I$(AMGX)/include $< build/libgf.a -o $@ $(AMGX_LINK)

build/gfrun_exact: tests/gfrun.cu build/libgf.a Makefile
	$(NVCC) $(NVFLAGS) $< build/libgf.a -o $@ $(LDCUDA)

# potentialFoam twin (initialisation of steady cases), with AMGX; gfpotential_exact: native solvers only
build/gfpotential: tests/gfpotential.cu src/amgx_pressure.cuh configs/amgx_pressure_fp64.json build/libgf.a Makefile
	$(NVCC) $(NVFLAGS) -DGF_AMGX -I$(AMGX)/include $< build/libgf.a -o $@ $(AMGX_LINK)

build/gfpotential_exact: tests/gfpotential.cu build/libgf.a Makefile
	$(NVCC) $(NVFLAGS) $< build/libgf.a -o $@ $(LDCUDA)

build/test_solvers: tests/test_solvers.cu build/libgf.a
	$(NVCC) $(NVFLAGS) $< build/libgf.a -o $@ $(LDCUDA)

build/bench_ldu: tests/bench_ldu.cu build/libgf.a
	$(NVCC) $(NVFLAGS) $< build/libgf.a -o $@ $(LDCUDA)

build/test_chebyshev: tests/test_chebyshev.cu build/libgf.a
	$(NVCC) $(NVFLAGS) $< build/libgf.a -o $@ $(LDCUDA)

build/test_pressure_chebyshev: tests/test_pressure_chebyshev.cu build/libgf.a
	$(NVCC) $(NVFLAGS) $< build/libgf.a -o $@ $(LDCUDA)

AMGX ?= $(CURDIR)/third_party/AMGX
# Link CUDA dependencies directly: AMGX's build can contain an empty RUNPATH.
AMGX_LINK = $(LDCUDA) -L$(AMGX)/build -Xlinker -rpath=$(AMGX)/build -Xlinker --disable-new-dtags -lamgxsh -Xlinker --no-as-needed -lcublas -lcusparse -lcusolver
build/bench_amgx: tests/bench_amgx.cu build/libgf.a Makefile
	$(NVCC) $(NVFLAGS) -I$(AMGX)/include $< build/libgf.a -o $@ $(AMGX_LINK)

build/bench_amgx_fp32: tests/bench_amgx.cu build/libgf.a Makefile
	$(NVCC) $(NVFLAGS) -DGF_AMGX_FP32 -I$(AMGX)/include $< build/libgf.a -o $@ $(AMGX_LINK)

build/gfrun_amgx: tests/gfrun.cu src/amgx_pressure.cuh build/libgf.a Makefile
	$(NVCC) $(NVFLAGS) -DGF_AMGX -DGF_DEFAULT_AMGX -I$(AMGX)/include $< build/libgf.a -o $@ $(AMGX_LINK)

build/gfrun_amgx_fp32: tests/gfrun.cu src/amgx_pressure.cuh build/libgf.a Makefile
	$(NVCC) $(NVFLAGS) -DGF_AMGX -DGF_DEFAULT_AMGX -DGF_AMGX_FP32 -I$(AMGX)/include $< build/libgf.a -o $@ $(AMGX_LINK)

build/gfrun_amgx_fp32_correction: tests/gfrun.cu src/amgx_pressure.cuh build/libgf.a Makefile
	$(NVCC) $(NVFLAGS) -DGF_AMGX -DGF_DEFAULT_AMGX -DGF_AMGX_FP32 -DGF_AMGX_CORRECTION -I$(AMGX)/include $< build/libgf.a -o $@ $(AMGX_LINK)

build/test_amgx_cheby4: tests/test_amgx_cheby4.cpp Makefile
	$(CXX) $(CXXFLAGS) -Wno-deprecated-enum-enum-conversion -I$(AMGX)/include $< -o $@ $(AMGX_LINK)

# Device mover against the host mover on a sliding-mesh case: build/test_gpumover CASE
build/test_gpumover: tests/test_gpumover.cu build/libgf.a
	$(NVCC) $(NVFLAGS) $< build/libgf.a -o $@ $(LDCUDA)
