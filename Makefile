# GCPU build. Needs the CUDA toolkit (nvcc 12.8 tested), g++ and libibverbs-dev (RDMA lanes).
#   make                      engine, RDMA server/client, agentd (+ python3 / cc kernels), host test libraries, rvvm
#   make tokenizer MODEL=DIR  GPU tokenizer tables from DIR/tokenizer-compat/tokenizer.json
#   make gpu-tests            GPU shell / tokenizer differential tests
#   make test                 CPU tests (scripts/test_cpu.sh)
#   make stack-check          GPU stack budget of the shell (ptxas; ~20 min, or LOG=ptxas.log to reuse a build log)
NVCC ?= $(shell command -v nvcc || echo /usr/local/cuda/bin/nvcc)
ARCH ?= sm_80
CXX ?= g++
SUP = -diag-suppress 1650,20011,20014,177,550
S = sandbox/csrc
HDR = $(wildcard $(S)/*.h $(S)/*.cuh vm/src/*.h) core/csrc/abi.h

all: core sandbox vm

vm:
	$(MAKE) -C vm CUDA=$(dir $(NVCC)).. ARCH="-gencode arch=compute_$(ARCH:sm_%=%),code=$(ARCH)"

core:
	cd core && NVCC=$(NVCC) ARCH=$(ARCH) ./build.sh

sandbox: $(S)/libsbx_host.so $(S)/libsbx_tok_host.so $(S)/libsbx_re_host.so $(S)/libsbx_agentd.so

$(S)/libsbx_host.so: $(S)/sbx_host.cpp $(HDR)
	$(CXX) -O2 -std=c++17 -fPIC -shared -o $@ $<
$(S)/libsbx_tok_host.so: $(S)/tok_host.cpp $(HDR)
	$(CXX) -O2 -std=c++17 -fPIC -shared -o $@ $<
$(S)/libsbx_re_host.so: $(S)/re_host.cpp $(HDR)
	$(CXX) -O2 -std=c++17 -fPIC -shared -o $@ $<
# agentd links three GPU programs: the agent runtime, python3's kernel (pyvm) and the C toolchain's (cvm).
# agentd.cu alone takes ~30 min in ptxas; the separate objects keep the other two quick to rebuild.
NVO = $(NVCC) -O2 -std=c++17 -arch=$(ARCH) -Xcompiler -fPIC $(SUP) -c
$(S)/obj/agentd.o: $(S)/agentd.cu $(HDR)
	@mkdir -p $(S)/obj
	$(NVO) -o $@.tmp $< && mv -f $@.tmp $@
$(S)/obj/pyvm.o: $(S)/pyvm.cu $(HDR)
	@mkdir -p $(S)/obj
	$(NVO) -o $@.tmp $< && mv -f $@.tmp $@
$(S)/obj/cvm.o: $(S)/cvm.cu $(HDR)
	@mkdir -p $(S)/obj
	$(NVO) -o $@.tmp $< && mv -f $@.tmp $@
$(S)/libsbx_agentd.so: $(S)/obj/agentd.o $(S)/obj/pyvm.o $(S)/obj/cvm.o
	$(NVCC) -arch=$(ARCH) -shared -o $@.tmp $^ -lcuda && mv -f $@.tmp $@

gpu-tests: $(S)/sh_gpu_test $(S)/tok_gpu_test
$(S)/sh_gpu_test: $(S)/sh_gpu_test.cu $(HDR)
	$(NVCC) -O2 -std=c++17 -arch=$(ARCH) $(SUP) -o $@ $<
$(S)/tok_gpu_test: $(S)/tok_gpu_test.cu $(HDR)
	$(NVCC) -O2 -std=c++17 -arch=$(ARCH) -diag-suppress 1650 -o $@ $<

tokenizer:
	@test -n "$(MODEL)" || (echo "usage: make tokenizer MODEL=<model view dir>"; exit 2)
	mkdir -p sandbox/data
	python sandbox/py/tok_build.py $(MODEL)/tokenizer-compat/tokenizer.json sandbox/data/qwen4.sbxt

test: sandbox
	./scripts/test_cpu.sh

stack-check:
	cd sandbox && python3 tests/stack_budget.py $(if $(LOG),--log $(abspath $(LOG)),)

clean:
	rm -rf $(S)/obj; $(MAKE) -C vm clean; rm -f $(S)/*.so $(S)/sh_gpu_test $(S)/tok_gpu_test core/gcpu_core/*.so core/gcpu_core/gcpu-rdma

.PHONY: all core sandbox vm stack-check gpu-tests tokenizer test clean
