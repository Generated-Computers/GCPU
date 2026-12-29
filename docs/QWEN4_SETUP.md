# Setting up Qwen4-35B-A3B for GCPU

Tested on Linux x86-64 with A100-SXM4-80GB GPUs, NVIDIA driver 570 (CUDA 12.8) and the CUDA 12.8 toolkit.

## 1. Python environment

vLLM 0.33 and newer ship CUDA 13 wheels only; with a CUDA 12.8 driver use vLLM 0.32.0 built for cu129:

```
python3.11 -m venv ~/gcpu-env && . ~/gcpu-env/bin/activate
pip install vllm==0.32.0 --extra-index-url https://download.pytorch.org/whl/cu129   # pulls torch 2.13.0+cu129
pip install -r requirements.txt
export CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH
export VLLM_USE_FLASHINFER_SAMPLER=0
```

## 2. The model

```
./gcpu pull Qwen/Qwen4-35B-A3B-FP8      # 60 GB into ~/.gcpu/models (--dir DIR: elsewhere)
```

vLLM 0.32 has the model code under the name `qwen4_exp`; `gcpu pull` renames the four config fields on the way
(the original stays as `config.orig.json`). See [MODELS.md](MODELS.md). The older way still works: `hf download
Qwen/Qwen4-35B-A3B-FP8`, then `python scripts/make_qwen4_view.py <snapshot dir> ~/qwen4-fp8-view`, a folder of symlinks
with the renamed config.

## 3. Build

```
make                                  # engine, RDMA server and client, agentd, host test libraries (ARCH=sm_80)
make tokenizer MODEL=~/.gcpu/models/Qwen--Qwen4-35B-A3B-FP8   # GPU tokenizer tables (the server also builds them once)
make test                             # CPU tests
```

Other GPUs: `make ARCH=sm_90` (H100) or `sm_89`, `sm_86`, `sm_100`. Only A100 was tested end to end.

## 4. Run

```
./gcpu run Qwen/Qwen4-35B-A3B-FP8 --gpu 0 --port 8811 --agents 8
# or: python sandbox/py/frontend/gcpu_serve.py --model ~/qwen4-fp8-view --gpu 0 --port 8811 --agents 8
python sandbox/py/gcpu_console.py         # or open http://127.0.0.1:8811/console
```

Boot takes about 2 minutes (weights, graph capture). After READY the boot process is frozen (SIGSTOP) and the GPU
runs the model, the scheduler and the agents by itself.

### python3 for the agents

CPython 3.12 with SQLite and pytest, compiled to GPU code. On a GPU of compute capability 8.x (A100, A30, A40, ...):

```bash
make python        # a 51 MB download into sandbox/data, checked against vm/native/python.sha256
```

Run it again after you update GCPU: the server and this package must be of the same version, and the server says so if they are
not. Then restart the server; `/health` shows `"python": true`. Other GPUs need their own build: run `vm/native/build.sh` (a long
build with its own LLVM; see the comments in the script), pack it with `vm/native/package.py`, and install the archive with
`make python FILE=...`. For Blackwell B200 and B300 set `ARCH=sm_100` from the `toolchain` step on and `CUDA=` to a CUDA
12.8 or newer: one build runs on both (tested on a B300 with CUDA 13.1 and LLVM 23.1.7; build the sandbox libraries with
`make ARCH=sm_103` there). Without python3 everything else works: the server says so at startup, and agents are told not to try.

python3 runs on the GPU only. The server starts a private MPS daemon (`nvidia-cuda-mps-control`, part of the NVIDIA driver)
and gives python3 its own GPU address space, with about 2 GiB of stack. A call that runs past its time limit is stopped by
the GPU. If nothing can interrupt it, such as a runaway regex, its python3 worker is replaced, which takes about 8 s; the model
and the other agents keep running.

Useful boot options (`python -m gcpu_core.boot --help`):
- `--agentd N`, `--agentd-workers W`: agent slots and the worker blocks that run them in parallel.
- `--spec-mtp 3`: MTP speculative decoding.
- `--kv-block 64`: KV page packing; this is the default.
- `--prompt-cache N`: recurrent-state checkpoints of shared prompts; the default is 4.
- `--tenant-isolation`: no prefix sharing across clients (nor with a lane's previous client).
- `--gpu-mem F`: the fraction of GPU memory the engine takes; agentd's agents use part of the rest.
