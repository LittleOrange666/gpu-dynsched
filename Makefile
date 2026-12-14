# Linux / WSL build (CUDA 12.8+ for sm_120).
#   make                 build for RTX 30xx (sm_86), RTX 40xx (sm_89), H100 (sm_90), RTX 50xx (sm_120)
#   make ARCH=sm_90      build only one architecture (faster compile on the cluster)
#   make CUSPARSE=0      build without the cuSPARSE baseline
#   make check           quick correctness run on the current GPU
#   make test            host-only unit tests (no GPU needed)
#   make probe           build/hw_probe: block lifetimes / refill gaps / occupancy of the hw kernel
#                        build/atomic_probe: saturated rate of the single dyn queue counter
#                        build/coarse: hw with R rows per warp vs. static_cyclic (Table 6)
NVCC     ?= nvcc
CUSPARSE ?= 1
ARCH     ?= all

ifeq ($(ARCH),all)
  GENCODE = -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
            -gencode arch=compute_90,code=sm_90 -gencode arch=compute_120,code=sm_120
else
  GENCODE = -arch=$(ARCH)
endif

NVFLAGS = -O3 -std=c++17 -lineinfo $(GENCODE) -Xcompiler -fopenmp
LIBS    = -lgomp
ifeq ($(CUSPARSE),1)
  NVFLAGS += -DUSE_CUSPARSE
  LIBS    += -lcusparse
endif

BIN = build/dynsched

all: $(BIN)

$(BIN): src/main.cu src/workload.hpp
	@mkdir -p build
	$(NVCC) $(NVFLAGS) src/main.cu -o $@ $(LIBS)

check: $(BIN)
	./$(BIN) --check --csv build/check.csv

test:
	@mkdir -p build
	g++ -O2 -fopenmp -std=c++17 tests/test_workload.cpp -o build/test_workload && ./build/test_workload

probe: build/hw_probe build/atomic_probe build/coarse

build/hw_probe: tests/hw_probe.cu
	@mkdir -p build
	$(NVCC) -O3 -std=c++17 $(GENCODE) $< -o $@

build/atomic_probe: tests/atomic_probe.cu
	@mkdir -p build
	$(NVCC) -O3 -std=c++17 $(GENCODE) $< -o $@

build/coarse: tests/coarse.cu src/workload.hpp
	@mkdir -p build
	$(NVCC) -O3 -std=c++17 $(GENCODE) -Xcompiler -fopenmp $< -o $@ -lgomp

clean:
	rm -rf build

.PHONY: all check test probe clean
