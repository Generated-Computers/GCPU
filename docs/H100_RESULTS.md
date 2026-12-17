# Independent H100 results

Measured by [@Lady-Qingyu](https://github.com/Lady-Qingyu) on NVIDIA H100 80GB GPUs, and published here with permission.
The full report, with hardware, commands, logs and caveats, is in
[issue #2](https://github.com/Generated-Computers/GCPU/issues/2). We have not run GCPU on an H100 ourselves.

**Read the numbers with these limits in mind:** the node was shared, most results are single runs, and clients used shared
memory, while our A100 streaming numbers used RDMA. GCPU was built with `ARCH=sm_90` at revision `ef6cfbf` unless another one is given; vLLM was 0.32.0.
GCPU's engine used no host CPU in any of these runs.

## Streaming chat (Llama-3.1-8B, bf16)

| Concurrent requests | Time to first token, p50 (GCPU / vLLM) | Tokens/s (GCPU / vLLM) | p95 gap between tokens (GCPU / vLLM) |
|---:|---|---|---|
| 4 | **29.4** / 33.8 ms | **620.5** / 586.5 | **6.35** / 7.56 ms |
| 16 | **35.3** / 64.9 ms | **2,104** / 2,094 | 13.04 / **8.59** ms |
| 64 | **54.5** / 309.4 ms | **6,142** / 5,703 | 25.80 / **11.99** ms |

As on the A100, GCPU starts answers sooner, and the gaps between later tokens vary more under load.

## Qwen4-35B-A3B FP8 (tokens/s)

| Setup | Batch | GCPU | vLLM | GCPU / vLLM |
|---|---:|---:|---:|---:|
| Plain decoding, 1 GPU | 1 | 194.9 | 193.6 | 1.01x |
| Plain decoding, 1 GPU | 64 | **3,965.6** | 3,241.0 | 1.22x |
| MTP k=3, 1 GPU | 1 | 401.5 | **471.7** | 0.85x |
| MTP k=3, 1 GPU | 64 | **4,995.8** | 3,931.7 | 1.27x |
| MTP k=3, 2 GPUs | 1 | 483.7 | **515.1** | 0.94x |
| MTP k=3, 2 GPUs | 32 | **4,517.6** | 4,350.7 | 1.04x |

With MTP, vLLM is faster for a single request on the H100. On the A100 it is the other way round.

## Correctness

- **Prompt cache:** `core/tests/prompt_cache_stat.py` passes: restoring a cached prefix makes no detectable difference, and
  a code that is only in the cached prefix is recalled 96/96 times.
- **Same tokens as vLLM** (`core/tests/acceptance.py --batch-invariant`): **64/64** for Llama-3.1-8B, Qwen3-8B and OLMoE-1B-7B
  on 1 GPU, and for Qwen3-32B on 4 GPUs at `fb7f51d`.
  Earlier runs of Qwen3-32B gave 34/64 at `ef6cfbf`, and 41/64 and 36/64 at `4fa1ec8`. These runs led to the cause: the
  reference and the engine were compiled separately, and the compiler chose different matmul kernels. The test now compiles
  both sides the same way (see [core/README.md](../core/README.md#qwen3-32b-on-4a100-step-5)).
