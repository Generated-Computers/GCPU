# GCPU build. Needs the CUDA toolkit (nvcc 12.8 tested), g++ and libibverbs-dev (RDMA lanes).
#   make                      engine, RDMA server/client, agentd (+ python3 / cc kernels), host test libraries, rvvm
#   make tokenizer MODEL=DIR  GPU tokenizer tables from DIR/tokenizer-compat/tokenizer.json
#   make python               the GPU-native python3 for the agents, prebuilt (compute capability 8.x; 51 MB download)
#   make gpu-tests            GPU shell / tokenizer differential tests
#   make test                 CPU tests (scripts/test_cpu.sh)
#   make stack-check          GPU stack budget of the shell (ptxas; ~20 min, or LOG=ptxas.log to reuse a build log)
NVCC ?= $(shell command -v nvcc || echo /usr/local/cuda/bin/nvcc)
ARCH ?= sm_80
CXX ?= g++
SUP = -diag-suppress 1650,20011,20014,177,550
S = sandbox/csrc
HDR = $(wildcard $(S)/*.h $(S)/*.cuh vm/src/*.h) vm/native/npyvm_abi.h core/csrc/abi.h

all: core sandbox vm

# Opt-in helper for Blackwell (ARCH=sm_120). Experimental: the sm_120 path is
# tested on two devices (RTX 5090 + RTX 5070 Ti, driver 621.47, WSL2).
# sm_120 needs nvcc 12.8+ (first CUDA with sm_120 codegen); the default build
# (ARCH=sm_80, CUDA 12.8) never builds or loads this helper.
# See docs/blackwell-sm120.md.
.PHONY: memcpy-fix
memcpy-fix: core/gcpu_core/adapters/memcpy_fix.cu
	$(NVCC) -O2 -std=c++17 -arch=$(ARCH) -Xcompiler -fPIC -shared -o core/gcpu_core/adapters/memcpy_fix.so.tmp $< -lcuda
	mv -f core/gcpu_core/adapters/memcpy_fix.so.tmp core/gcpu_core/adapters/memcpy_fix.so

vm:
	$(MAKE) -C vm CUDA=$(dir $(NVCC)).. ARCH="-gencode arch=compute_$(ARCH:sm_%=%),code=$(ARCH)"

core:
	cd core && NVCC=$(NVCC) ARCH=$(ARCH) ./build.sh

sandbox: $(S)/libsbx_host.so $(S)/libsbx_tok_host.so $(S)/libsbx_re_host.so $(S)/libsbx_agentd.so agentd-npy

$(S)/libsbx_host.so: $(S)/sbx_host.cpp $(HDR)
	$(CXX) -O2 -std=c++17 -fPIC -shared -o $@ $<
$(S)/libsbx_tok_host.so: $(S)/tok_host.cpp $(HDR)
	$(CXX) -O2 -std=c++17 -fPIC -shared -o $@ $<
$(S)/libsbx_re_host.so: $(S)/re_host.cpp $(HDR)
	$(CXX) -O2 -std=c++17 -fPIC -shared -o $@ $<
# agentd links the agent runtime, parallel -dc shell units (awk, jq, git), python3's kernel (pyvm) and C (cvm).
NVO = $(NVCC) -O2 -std=c++17 -arch=$(ARCH) -Xcompiler -fPIC $(SUP) -c
NVDC = $(NVCC) -O2 -std=c++17 -arch=$(ARCH) -Xcompiler -fPIC $(SUP) -dc -DSBX_RDC
RDC_OBJS = $(S)/obj/sbx_awk_cu.o $(S)/obj/sbx_jq_cu.o $(S)/obj/sbx_git_cu.o
$(S)/obj/sbx_awk_cu.o: $(S)/sbx_awk_cu.cu $(S)/sbx_awk.h $(S)/sbx_sh.h $(S)/sbx_sh_lang.h
	@mkdir -p $(S)/obj
	$(NVDC) -o $@.tmp $< && mv -f $@.tmp $@
$(S)/obj/sbx_jq_cu.o: $(S)/sbx_jq_cu.cu $(S)/sbx_jq.h $(S)/sbx_sh.h $(S)/sbx_sh_lang.h
	@mkdir -p $(S)/obj
	$(NVDC) -o $@.tmp $< && mv -f $@.tmp $@
$(S)/obj/sbx_git_cu.o: $(S)/sbx_git_cu.cu $(wildcard $(S)/sbx_git*.h) $(S)/sbx_sh.h $(S)/sbx_sh_lang.h
	@mkdir -p $(S)/obj
	$(NVDC) -o $@.tmp $< && mv -f $@.tmp $@
$(S)/obj/agentd.o: $(S)/agentd.cu $(HDR)
	@mkdir -p $(S)/obj
	$(NVDC) -o $@.tmp $< && mv -f $@.tmp $@
$(S)/obj/pyvm.o: $(S)/pyvm.cu $(HDR)
	@mkdir -p $(S)/obj
	$(NVO) -o $@.tmp $< && mv -f $@.tmp $@
$(S)/obj/cvm.o: $(S)/cvm.cu $(HDR)
	@mkdir -p $(S)/obj
	$(NVO) -o $@.tmp $< && mv -f $@.tmp $@
$(S)/libsbx_agentd.so: $(S)/obj/agentd.o $(RDC_OBJS) $(S)/obj/pyvm.o $(S)/obj/cvm.o
	$(NVCC) -arch=$(ARCH) -shared -o $@.tmp $^ -lcuda && mv -f $@.tmp $@
$(S)/obj/npyvm.o: $(S)/npyvm.cu $(HDR)
	@mkdir -p $(S)/obj
	$(NVO) -o $@.tmp $< && mv -f $@.tmp $@
$(S)/obj/vm_fs.o: vm/src/fs.cpp vm/src/vm.h
	@mkdir -p $(S)/obj
	$(NVO) -Ivm/src -o $@.tmp $< && mv -f $@.tmp $@
agentd-npy: $(S)/libsbx_agentd_npy.so $(S)/npyvm-mps
$(S)/libsbx_agentd_npy.so: $(S)/obj/agentd.o $(RDC_OBJS) $(S)/obj/npyvm.o $(S)/obj/cvm.o $(S)/obj/vm_fs.o
	$(NVCC) -arch=$(ARCH) -shared -o $@.tmp $^ -lcuda -ldl && mv -f $@.tmp $@
$(S)/npyvm-mps: $(S)/npyvm_mps.cu $(S)/npyvm_mps.h $(S)/obj/vm_fs.o $(HDR)
	$(NVCC) -O2 -std=c++17 -arch=$(ARCH) $(SUP) -o $@.tmp $(S)/npyvm_mps.cu $(S)/obj/vm_fs.o -lcuda && mv -f $@.tmp $@
$(S)/agentd-rdma: $(S)/agentd_rdma.c core/csrc/rdma_common.h
	gcc -O2 -Wall -Icore/csrc -o $@.tmp $(S)/agentd_rdma.c -libverbs && mv -f $@.tmp $@
$(S)/libagentd_rdma.so: $(S)/agentd_rdma_client.c core/csrc/rdma_common.h
	gcc -O2 -Wall -fPIC -shared -Icore/csrc -o $@.tmp $(S)/agentd_rdma_client.c -libverbs && mv -f $@.tmp $@
agentd-rdma: $(S)/agentd-rdma $(S)/libagentd_rdma.so
$(S)/obj/sbx_sandbox_gpu.o: $(S)/sbx_sandbox_gpu.cu $(S)/sbx_net_crypto.h $(HDR)
	@mkdir -p $(S)/obj
	$(NVDC) -o $@.tmp $< && mv -f $@.tmp $@
$(S)/libsbx_sandbox_gpu.so: $(S)/obj/sbx_sandbox_gpu.o $(RDC_OBJS) $(S)/obj/npyvm.o $(S)/obj/vm_fs.o
	$(NVCC) -arch=$(ARCH) -shared -o $@.tmp $^ -lcuda -ldl && mv -f $@.tmp $@
sandbox-gpu: $(S)/libsbx_sandbox_gpu.so

gpu-tests: $(S)/sh_gpu_test $(S)/tok_gpu_test
$(S)/obj/sh_gpu_test.o: $(S)/sh_gpu_test.cu $(HDR)
	@mkdir -p $(S)/obj
	$(NVDC) -o $@.tmp $< && mv -f $@.tmp $@
$(S)/sh_gpu_test: $(S)/obj/sh_gpu_test.o $(RDC_OBJS)
	$(NVCC) -arch=$(ARCH) -o $@.tmp $^ && mv -f $@.tmp $@
$(S)/obj/vfs_fork_bench.o: $(S)/vfs_fork_bench.cu $(HDR)
	@mkdir -p $(S)/obj
	$(NVDC) -o $@.tmp $< && mv -f $@.tmp $@
$(S)/vfs_fork_bench: $(S)/obj/vfs_fork_bench.o $(RDC_OBJS)
	$(NVCC) -arch=$(ARCH) -o $@.tmp $^ && mv -f $@.tmp $@
$(S)/tok_gpu_test: $(S)/tok_gpu_test.cu $(HDR)
	$(NVCC) -O2 -std=c++17 -arch=$(ARCH) -diag-suppress 1650 -o $@ $<

tokenizer:
	@test -n "$(MODEL)" || (echo "usage: make tokenizer MODEL=<model view dir>"; exit 2)
	mkdir -p sandbox/data
	python sandbox/py/tok_build.py $(MODEL)/tokenizer-compat/tokenizer.json sandbox/data/qwen4.sbxt

# vm/native/package.py makes the archive. FILE=PATH installs a local copy instead of downloading it.
PY_PKG = gcpu-python-3.12-sm80.tar.gz
PY_URL ?= https://github.com/Generated-Computers/GCPU/releases/download/python-3.12-sm80-3/$(PY_PKG)
python:
	@mkdir -p sandbox/data && cd sandbox/data && set -e; \
	if [ -n "$(FILE)" ]; then cp "$(FILE)" $(PY_PKG); else curl -fL --retry 3 -o $(PY_PKG) $(PY_URL); fi; \
	sha256sum -c ../../vm/native/python.sha256; \
	rm -rf python_usr python_sql.cubin python_licenses; tar xzf $(PY_PKG) python_sql.cubin python_usr licenses; \
	mv licenses python_licenses; rm $(PY_PKG); echo "python3 is installed in sandbox/data: restart gcpu_serve"

test: sandbox
	./scripts/test_cpu.sh

demo: sandbox-gpu $(S)/vfs_fork_bench
	python3 scripts/demo.py --gpu $(or $(GPU),0)

bench-sandbox: sandbox-gpu $(S)/vfs_fork_bench
	python3 bench/sandbox_vs_host.py --gpu $(or $(GPU),0)

bench-scale: sandbox-gpu $(S)/vfs_fork_bench
	python3 bench/sandbox_scale_bench.py --gpu $(or $(GPU),0)

bench-nvptx: sandbox-gpu
	python3 bench/native_nvptx_bench.py --gpu $(or $(GPU),0) --slots $(or $(SLOTS),8)

test-core-cc: core
	$(NVCC) -O2 -std=c++17 -arch=$(ARCH) -o /tmp/test_cc_explicit_lane core/tests/test_cc_explicit_lane.cu -Lcore/gcpu_core -Xlinker -rpath,$(abspath core/gcpu_core) -lgcpu_core
	CUDA_VISIBLE_DEVICES=$(or $(GPU),0) /tmp/test_cc_explicit_lane

test-top-kp: core
	$(NVCC) -O2 -std=c++17 -arch=$(ARCH) -o /tmp/test_top_kp_sampling core/tests/test_top_kp_sampling.cu -Lcore/gcpu_core -Xlinker -rpath,$(abspath core/gcpu_core) -lgcpu_core
	CUDA_VISIBLE_DEVICES=$(or $(GPU),0) /tmp/test_top_kp_sampling

stack-check:
	cd sandbox && ARCH=$(ARCH) NVCC=$(NVCC) python3 tests/stack_budget.py $(if $(LOG),--log $(abspath $(LOG)),)

clean:
	rm -rf $(S)/obj; $(MAKE) -C vm clean; rm -f $(S)/*.so $(S)/sh_gpu_test $(S)/tok_gpu_test core/gcpu_core/*.so core/gcpu_core/gcpu-rdma

.PHONY: all python core sandbox sandbox-gpu agentd-npy agentd-rdma vm stack-check gpu-tests tokenizer test demo bench-sandbox bench-scale bench-nvptx test-core-cc test-top-kp clean
