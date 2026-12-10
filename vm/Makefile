# rvvm: many-hart RV32IMA emulator (CPU reference + GPU interpreter + NVRTC JIT)
CUDA ?= /usr/local/cuda-12.8
NVCC = $(CUDA)/bin/nvcc
ARCH ?= -gencode arch=compute_80,code=sm_80
CXXFLAGS = -O2 -std=c++17 -Isrc -Ibuild -DRVVM_BUILD_DIR=\"$(abspath build)\"
SRCS = src/main.cpp src/vm.cpp src/ref.cpp src/gpu.cu src/jit.cpp src/fs.cpp
HDRS = $(wildcard src/*.h)

all: build/rvvm build/librvvm.so

# the JIT's runtime headers are embedded in the binary (NVRTC gets them as strings)
build/jit_headers.inc: src/rv.h src/lx_sbx.h src/linux.h src/exec.h src/gpu_rt.h src/pyvm_abi.h src/pyvm_kern.h
	@mkdir -p build
	for f in rv.h lx_sbx.h linux.h exec.h gpu_rt.h pyvm_abi.h pyvm_kern.h; do printf '{"%s", R"RVVMHDR(' $$f; cat src/$$f; printf ')RVVMHDR"},\n'; done > $@

build/rvvm: $(SRCS) $(HDRS) build/jit_headers.inc
	@mkdir -p build
	$(NVCC) $(CXXFLAGS) $(ARCH) -Xcompiler -Wall -o $@ $(SRCS) -lnvrtc -lcuda -lpthread

build/librvvm.so: src/capi.cpp src/vm.cpp src/ref.cpp src/gpu.cu src/jit.cpp src/fs.cpp $(HDRS) build/jit_headers.inc
	@mkdir -p build
	$(NVCC) $(CXXFLAGS) $(ARCH) -shared -Xcompiler -fPIC -o $@ src/capi.cpp src/vm.cpp src/ref.cpp src/gpu.cu src/jit.cpp src/fs.cpp -lnvrtc -lcuda -lpthread

guests:
	guests/build.sh

clean:
	rm -rf build
.PHONY: all guests clean
