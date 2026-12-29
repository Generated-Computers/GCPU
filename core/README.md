# GCPU core: the kernel of the GPU OS

GCPU is an operating system that runs on the GPU and turns it into a standalone computer for inference ([overview](../README.md)). `core` is its kernel: a GPU-resident inference engine for agents. The CPU **boots** it; after that the GPU runs everything by itself:
- admitting requests, continuous batching with chunked prefill;
- KV-block allocation, a **prefix cache** with LRU eviction, **preemption** of idle agents;
- **agents that park** at a tool call with their KV kept on the GPU and **resume** with only the tool result to prefill;
- **priorities and deadlines**; arrival coalescing and **cost-planned prefill batching** from graph times the GPU measures itself;
- model steps, sampling, publishing tokens;
- **tensor parallel** over NVLink: one process per GPU, all following the scheduler on GPU 0;
- **speculative decoding** with an EAGLE-3 draft head or n-gram drafts; the output is identical to decoding one token at a time.

**The current focus model is Qwen4-35B-A3B (FP8, one A100); the numbers below are from the earlier Qwen3-32B work.** On 4×A100 it decodes **72 tok/s per stream in bf16** (vLLM: 72), **~130–185 tok/s with EAGLE-3** (exact), and **~230–290 tok/s with AWQ int4 weights + EAGLE-3**, with no server CPU after boot. [Results](#qwen3-32b-on-4a100-step-5).

Clients reach it through shared memory on the same host, or **from other machines over RDMA**: the NIC writes their requests into the engine's rings and reads their tokens back, so the server's CPU does nothing per request or per token in either case. Clients tokenize and detokenize themselves.

The model math comes from an existing library, **vLLM** by default, with **HF transformers** as a fallback. gcpu captures that library's model step as CUDA graphs and drives them from a loop that never returns to the host.

This covers steps 1–5 of [../SIMPLIFY_PLAN.md](../SIMPLIFY_PLAN.md).

```
 BOOT (CPU, once: ~25-40 s for 8B)               STEADY STATE (GPU only)
 adapter loads the model with the library  ─▶  WHILE (not stopped) {                        one host launch, ever
 captures decode buckets 1..256 and mixed       sample_kernel  greedy / exact sampling, 16 blocks per row
 token budgets 32..8192 as raw graphs,          sched_kernel   publish tokens, end or park turns, cache full KV
 times each graph once (cost model)                            blocks; submit / resume / cancel from the ring;
 engine builds one resident graph, launches                    KV for waiting requests (cache lookup, LRU evict,
 boot process parks (or is SIGSTOPped)                         preempt parked agents); pick a decode or mixed
                                                               step (priority, deadline, cost-planned batching);
 clients: mmap /dev/shm/<name>, no CUDA                        write the library's input buffers in place
 remote clients: gcpu-rdma (connects only)      IF(g0){decode B=1} ... IF(gk){mixed 8192 tokens}
                                               }
 remote client ──RDMA WRITE request──▶ NIC ──DMA──▶ its lane's request ring (pinned host memory) ◀── GPU reads
 remote client ◀──RDMA READ tokens─── NIC ◀──DMA── its lane's token ring                         ◀── GPU writes
```

## Files (~4,300 lines, plus ~2,400 lines of tests)

| File | What it is |
|---|---|
| [csrc/abi.h](csrc/abi.h) | The whole contract: **one control block and one pair of rings per client lane** in shared memory (SUBMIT / RESUME / CANCEL records in, token records out), plus the boot-time model ABI (`GcpuBoot`) |
| [csrc/engine.cu](csrc/engine.cu) | The resident loop: scheduler, KV block allocator and prefix cache, GPU sampler, speculative decoding (n-gram drafts, EAGLE-3 replays, acceptance), the tensor-parallel plan and follower loop, and the graph builder (`WHILE` + `IF` nodes) |
| [csrc/rdma_server.c](csrc/rdma_server.c) | **`gcpu-rdma`**: exposes a running engine to remote clients. Per client it claims a lane, registers only that lane's memory with the NIC and connects an RC queue pair; then it does nothing (it can be SIGSTOPped) |
| [csrc/rdma_client.c](csrc/rdma_client.c), [csrc/rdma_common.h](csrc/rdma_common.h) | `libgcpu_rdma.so`: the client side (one-sided RDMA WRITE of requests, READ of tokens), and the handshake shared with the server |
| [gcpu_core/abi.py](gcpu_core/abi.py) | Python mirror of the ABI and a **client that needs only numpy and mmap** (no CUDA, no torch): `submit(..., park=True)`, `resume(...)`, `cancel(...)`, `poll()` |
| [gcpu_core/rdma.py](gcpu_core/rdma.py) | `RdmaClient`: the same interface over RDMA, for clients on other machines (libibverbs, no CUDA) |
| [gcpu_core/text.py](gcpu_core/text.py) | Client-side text: chat template, tokenization, incremental detokenization (`TextClient`, `python -m gcpu_core.text`) |
| [gcpu_core/engine.py](gcpu_core/engine.py) | ctypes binding, used by the boot process only |
| [gcpu_core/adapters/vllm.py](gcpu_core/adapters/vllm.py) | **vLLM adapter** (default). It uses vLLM's model loader, torch.compile, KV-cache layout and attention-metadata builders, but none of vLLM's engine, scheduler or processes. It works for any architecture and quantization vLLM supports with a single KV-cache group |
| [gcpu_core/adapters/hf.py](gcpu_core/adapters/hf.py) | HF transformers adapter, for any model using HF's `AttentionInterface`. bf16 runs vLLM's FlashAttention-2 kernel; fp32 runs a reference path with one sequence per mixed step |
| [gcpu_core/adapters/common.py](gcpu_core/adapters/common.py) | The adapter contract, the model-ABI buffers, the raw-graph capture handoff, boot-time graph timing |
| [gcpu_core/boot.py](gcpu_core/boot.py) | Boot CLI: load, capture, time, launch, park. With `--tp N` it starts ranks 1..N−1 itself. It refuses to boot onto the shm name of a live engine |
| [tests/](tests/) | ABI layout; acceptance (reference, boot, freeze, clients over shm or RDMA, compare); **agent workload** vs vLLM (`agents.py`, `agents_compare.py`, shm or RDMA); agent exactness vs vLLM batch-1 (`agent_ref.py`); agent mechanism tests (`agent_mech.py`); **CPU under load vs `vllm serve`** (`cpu_flat.py`); **speculative decoding on chat / summarize / edit tasks vs vLLM** (`bench_spec.py`); RDMA mechanism tests, smoke and latency (`rdma_mech.py`, `rdma_smoke.py`, `rdma_latency.py`); throughput vs vLLM; per-graph timing; logit parity |

### How gcpu and the library split the work

- **The library owns:**
  - the weights;
  - the model math;
  - the KV *tensors*;
  - the attention kernels and their metadata format.
- **gcpu owns:**
  - which KV *blocks* each request uses, and which cached blocks a new request can share;
  - the request lifecycle (including parked agents);
  - batching and scheduling;
  - sampling.
- **The model ABI** is the set of buffers the GPU scheduler rewrites before each graph replay:
  - `input_ids`, `positions`, `slot_mapping`, `block_table`, `seq_lens`, `query_start_loc`, `logits_idx` (inputs);
  - `logits` (output).

  These use vLLM's names and dtypes.
- **For vLLM**, the adapter builds each graph's attention metadata once with vLLM's own builder, from views of these buffers.
  - It then checks that the metadata references **nothing else** (kernel scratch buffers aside).
  - A backend that does per-step work on the host is refused at boot. FlashAttention and Triton attention pass; FlashInfer's CPU-side planning would not.
  - The adapter picks FlashAttention itself (Triton in fp32; vLLM's choice for MLA models). vLLM's own choice on Blackwell is FlashInfer, whose plan and decode/prefill split hide inside nested metadata where the check did not look: on a B300 the `vllm` adapter decoded `!!!!` until this (the `vllm32` adapter, the default with vLLM >= 0.32, was not affected). FlashInfer is now refused by name.
  - KV blocks: gcpu's block 0 is the trash block, the same as vLLM's null block.
  - The model is compiled at the full token budget first. A first trace at one token would fix the token dimension at 1 for every graph.

### Agents, prefix cache, preemption (step 3)

- **A request is an agent.** Its slot keeps the whole token history on the GPU (prompt, tool results, generated tokens); KV is valid for a prefix of it.
  - A turn ends at a stop token (EOS, a tool-call end token, ...) or `max_new`.
  - With `park=True` the slot and its KV stay: the last record carries `TOK_PARKED`.
  - `resume(req_id, tool_tokens, max_new)` appends the tool result and starts the next turn with a prefill of only the new tokens (plus the last generated token).
  - `cancel()` ends a request in any state and always answers `CANCELLED|FINAL`.
- **Prefix cache.** Every full KV block (prompt or generated) is published in a GPU hash table as soon as it is computed.
  - The key is a polynomial hash mod 2^61−1 of the block's whole token prefix (random base per boot).
  - Lookups are **exact**: a candidate must have the same tokens, the same parent block, and the parent's allocation generation must still match. A hash collision can only cause a miss.
  - Lookup is parallel over blocks (hashes, prefix scan, probes, chain check).
  - Two requests that computed the same block keep one copy (dedup).
  - Blocks nobody holds stay cached in an LRU ring (a released request's deepest blocks are evicted first) until their space is needed.
- **Memory.** KV is reserved per turn (history + `max_new`). If free + evictable blocks are not enough, **parked (idle) agents are preempted**, lowest priority first, then least recently parked.
  - A preempted agent's blocks become ordinary cached blocks. On resume it looks its history up and recomputes only what was evicted.
  - A waiting request never holds blocks, so there is no deadlock.
- **Scheduling.**
  - Order: priority (higher first), then deadline (earliest first), then arrival.
  - **Arrival coalescing:** when nothing is decoding and a step would hold only fresh prefills, the GPU waits up to `--coalesce-us` (default 1 ms) for more arrivals, so a burst of tool results shares a step. It skips the wait for priority > 0 and when the step is already full.
  - **Cost-planned prefill batching:** when the pending prefills of the top priority class all fit one step, the step takes the first batch of the shortest-first batching that minimizes their summed time to first token. This is an O(n²) dynamic program over **graph durations**, measured once at boot and then refined on the GPU at runtime (each replay's duration, moving average).
    - The chosen graph's padding is filled with a partial chunk of the next prompt.
    - Deadline-critical requests and long prompts use the plain order above.

### Client lanes and RDMA (step 4)

- **Lanes (ABI v4).** Each client owns one lane: a request ring that it alone writes and a token ring that only its requests' tokens go to (`--lanes`, default 16, up to 64).
  - A client needs no locks or atomics. One-sided RDMA could not provide them across clients anyway.
  - **Backpressure is per lane.** A lane whose token ring is nearly full stops running and admitting its own requests; other lanes are unaffected. Before step 4, one slow client held back everyone.
  - The GPU takes records **round-robin over lanes**, so a burst on one lane cannot starve the others. A request's tokens go to the lane that sent its latest SUBMIT or RESUME.
  - **A client that leaves leaves nothing behind.** The first GPU iteration that sees a lane free cancels the requests still on it, running or parked, and rejects records left in its ring (`LANE_CLOSED`). Before, parked agents kept their slots until the engine stopped, and the lane's next client met them: its ids are per lane, so it got `DUPLICATE`, or a RESUME continued the old client's conversation. A new client takes a lane only after two iterations, so that one always runs in between (`abi.Client` reserves the lane with its lock and does not hold the region's lock while it waits; `gcpu-rdma` waits too, compiled but not run here: no RDMA NIC).
  - **A local client that dies** (SIGKILL, crash) is noticed by the next client that connects. Each `abi.Client` holds an OFD lock on its lane's byte of the region file. The kernel drops the lock with the dead process's mapping, a few ms after it exits. Lanes whose bit in `lane_locked` is set but whose lock is free are freed, and the engine cancels their requests. agentd and `gcpu-rdma` do not lock, so their lanes are never taken for dead.
- **Records that land late or out of order.** Every record carries its ring index (lap tag) and a checksum.
  - A record whose tail is visible but whose bytes are not complete is **waited for**, up to `--record-wait-us` (default 2 ms), and only then rejected as `BAD_RECORD`.
  - This matters because neither RDMA nor PCIe orders the bytes for the GPU. On the client side, a token record is used only if its own lap tag and checksum match.
- **`gcpu-rdma`** (C, libibverbs only) connects remote clients:
  1. It writes an endpoint file `/dev/shm/<shm>.rdma` (mode 0600: address, port, a 32-byte secret made fresh at each start).
  2. Per client it checks the secret, claims a free lane (the same rule as local clients) and registers **only that lane** with the NIC: its request ring and `req_tail`/`tok_head` words writable, its token ring and the control page read-only. It then connects one RC queue pair.
  3. From then on the client's NIC writes request records and tails into the engine's pinned host memory, which the GPU polls, and reads token records and heads back. **No server CPU runs.** `gcpu-rdma` only notices disconnects, to free lanes, and can be SIGSTOPped like the boot process.
  - The handshake port listens on 127.0.0.1 by default (`--listen` to open it) and on any free port (written to the endpoint file).
  - The NIC enforces the memory regions: a client cannot read another lane or write the control page. It cannot stop the engine either.
- **GPUDirect (rings in GPU memory) is not used.** It needs `nvidia_peermem`, which an admin must load, and this driver does not support dma-buf (`CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED` = 0).
  - It is not needed for zero CPU: the NIC writes host memory and the GPU reads it over PCIe, with no CPU instruction in between.
  - With the module loaded, the request rings could move into GPU memory and save the GPU's polling round trip (~1–2 µs).
- **Text stays with the clients.** `TextClient` applies the chat template, tokenizes, and detokenizes incrementally as tokens stream in. The rings carry token ids only, so text work scales with the clients, not the server.

### Tensor parallel (step 5)

- **One process per GPU** (`--tp N`; `CUDA_VISIBLE_DEVICES` lists the GPUs). Rank r loads its shard with vLLM (rank r on `cuda:r`); every rank captures and times the same graphs in the same order.
- **Rank 0 runs the whole loop above.** After choosing a step it also writes a **plan** into its own device memory: the graph to replay, the model inputs, the block tables of the step's rows, and the sampling parameters.
- **Ranks > 0 run a follower loop**, `WHILE { follow_kernel ; IF(graph) ; sample ; done }`:
  - `follow_kernel` waits for the next plan over NVLink (CUDA IPC), copies it into the rank's own buffers, and selects the same graph;
  - the graph's collectives keep the ranks in lockstep. Rank 0 cannot finish step k (and overwrite plan k) before every rank has entered step k's all-reduces, which is after it copied plan k.
- **All collectives use vLLM's custom all-reduce** (NVLink peer memory), with its size limit raised to the largest step. No NCCL runs in the loop, so no host proxy thread is needed.
- **The logits are never gathered.** Each rank samples its own vocabulary columns (the Gumbel noise is keyed by the global token id) and writes the best (noisy) logit per row into rank 0's memory; rank 0 merges them. Rank 0 waits 4–25 µs per step for the other ranks' results.
- **Boot:** rank 0 starts the other ranks, hands them the plan's IPC handle, waits until their loops run, then launches. All N processes can be SIGSTOPped after READY; their pids are in the READY line.

### Speculative decoding

- **Verify steps.** A row is the request's last token plus d draft tokens; a VERIFY graph computes the logits of every token. The target's token is sampled at every position **with the noise it would have had decoding one token at a time** (same seed and position). Tokens are accepted up to and including the first that differs from the draft. So the output is **exactly** what plain decoding produces, greedy or sampled. KV entries of rejected drafts are simply overwritten later.
- **Drafts in mixed steps too.** Decode rows that ride along with prefill chunks also bring their drafts (mixed graphs then produce up to 256 logits rows). Without this, every new arrival's prefill held all decoding requests to one token.
- **The planner** picks, per step, the draft depth (0 = plain decode, 1..k) with the most expected tokens per nanosecond. It uses the measured graph and draft-replay times and each request's running acceptance rate. That rate starts from, and when not speculating drifts toward, the engine-wide rate; every 16th declined step speculates anyway, so a pessimistic start cannot switch speculation off.
- **n-gram drafts** (`--spec-ngram K`), on the GPU: the earliest occurrence of the longest suffix of 2..4 tokens in the request's history proposes the tokens that followed it (as vLLM's proposer does). They are free, and very effective when the answer copies the prompt (edits, extraction).
- **EAGLE-3 drafts** (`--spec-draft PATH --spec-k K`, e.g. RedHatAI/Qwen3-32B-speculator.eagle3, one transformer layer). This is vLLM's Eagle3 model, TP-sharded like the target:
  - **every target graph** also returns three auxiliary hidden layers, combines them (the draft's `fc`), and runs the draft layer over the step's tokens. This keeps the draft's KV cache caught up with the same block tables, for ~0.4 ms per step;
  - **draft replay graphs** (B rows × 1 token) advance the draft's state in place: KV slot, draft layer, greedy token (draft vocabulary mapped to the target's), next position. Replay 0 recomputes each row's last accepted position with its real next token; replays 1..k−1 produce the remaining drafts. Each replay is ~0.4 ms at TP=4;
  - a fill kernel copies the drafts into the verify step's inputs (and rank 0's history). With TP, every rank runs the same replays; the draft logits are made whole on every rank with a zero-padded custom all-reduce (32,000 columns), so the ranks agree on the drafts without exchanging them.

### What the GPU does per iteration

1. **Bookkeeping of the previous step, one thread per row:**
   - merge the sampler's 16 partial argmaxes;
   - append the token to the history; stop-token and length checks;
   - publish to the token ring in row order;
   - hash and publish the KV blocks the step completed (dedup);
   - end the turn: free the request (its cached blocks become evictable) or park it.
2. **Requests from the lanes**, round-robin, up to 64 records:
   - checksum and lap-tag validation; an incomplete record is waited for (up to 2 ms), then rejected;
   - SUBMIT takes a free slot (in order within its lane; that lane waits if none); RESUME appends to a parked request; CANCEL marks one;
   - a lane whose token ring is nearly full is skipped;
   - cancellations are answered and freed.
3. **KV for waiting requests**, in scheduling order: cache lookup, then eviction or preemption if needed.
4. **Choose the next step:**
   - **Mixed step** (any prefill pending):
     - decode rows first;
     - then prefill rows, planned as above or in scheduling order until the token budget (the largest mixed graph) or the row budget runs out;
     - the step goes into the smallest mixed graph that holds it.
   - **Decode step:** the smallest decode bucket that holds the decode rows.
   - Rows whose lane's token ring is nearly full are held back (per-lane backpressure).
   - If the library can only take one sequence per mixed step (HF in fp32), mixed and decode steps alternate.
5. **Write the library's input buffers** in parallel and set exactly one `IF` node.
   - Unused rows get zero length and `seq_len` 0.
   - Pad tokens write to the trash block.
6. **Publish** every lane's token tail and request head; **idle:** with nothing runnable (or while coalescing), the whole block polls all lanes' tails for up to 50 µs, then iterates.

**Loop overhead per model step** (8B models, A100):
- scheduler kernel: ~56–60 µs, of which bookkeeping ~5, ring ~5–9, cache work ~4–19 (grows with the prompt tokens of the step), choosing ~17–24, input writes ~10–18;
- sampler: 8–21 µs, depending on vocabulary size.

That is under 1% of an 8B decode step. On a B300 the scheduler kernel now takes 26 µs at 1 decode row and 42 µs at 64 (Qwen3-8B; it was 48–108 µs): see [docs/B300_RESULTS.md](../docs/B300_RESULTS.md#scheduler-kernel-per-step).

## Results (A100-SXM4-80GB, driver 570 / CUDA 12.8, vLLM 0.19.0, torch 2.10)

### Qwen4-35B-A3B on one A100: a hybrid model (Gated-DeltaNet + sparse attention + MoE)

Qwen4-35B-A3B has 40 layers in four-layer blocks: three Gated-DeltaNet layers (linear attention with a recurrent
state) and one QSA layer (full attention with a sparse indexer). Every layer is MoE (256 experts, 8 active). The
model also has per-layer and n-gram embeddings and a one-layer MTP draft head. The `vllm32` adapter drives vLLM
0.32's Worker; see `QWEN4_PLAN.md` for the setup on this box (driver 570).

What is different for a hybrid model:
- **No padding inside a row.** A padding token would run through the recurrent state, so every prefill row has an
  exact captured size. There are PREFILL_FRESH and PREFILL_CONT graphs of P rows × T tokens. The scheduler groups
  rows of the same kind and the same next chunk, and splits each prompt into exact sizes.
- **State blocks per slot.** Each slot reserves 1 block per recurrent group, or 1 + k with speculation. Speculation
  writes the state after each verified token into its own block. The engine rotates the slot's blocks so that
  column 0 is always the current state; the rejected states are just left behind, with no copies.
- **Metadata builders inside the graph.** vLLM's builders split batches on the CPU. gcpu calls them inside each
  captured graph: their CPU results become constants of the graph's shape, and their GPU work is replayed from the
  buffers the scheduler writes.

**FP8 weights on one A100 (TP=1).**
- Benchmark: `tests/bench_throughput.py --adapter vllm32`, random 128-token prompts, 256 output tokens.
- gcpu's boot process is frozen; it uses 0.0 s of host CPU.

| batch | gcpu | vLLM 0.32 | gcpu + MTP k=3 | vLLM + MTP k=3 |
|---|---|---|---|---|
| 1 | 122.5 | 120.0 | **274.7** | 203.8 |
| 8 | 635 | 640 | 838 | 939 |
| 16 | 988 | 1011 | 1220 | 1214 |
| 32 | 1622 | 1644 | 1837 | 1858 |
| 64 | 2262 | 2305 | **2709** | 2511 |

*Table: end-to-end tok/s.*

**Chat, copy and edit prompts, one at a time** (`tests/qwen4_spec.py`, `tests/qwen4_spec_vllm.py`).

| prompt | gcpu | gcpu + MTP k=3 | vLLM + MTP k=3 | gcpu + n-gram k=3 |
|---|---|---|---|---|
| chat (3 prompts) | 118–125 | 169–201 | 176–204 | 116–122 |
| copy a passage | 124.5 | 261 | 235 | 353 |
| rename in code | 124.5 | 241 | 218 | 221 |

*Table: tok/s per stream. vLLM's figures include prefill.*

**FP8 on two A100s (TP=2)**, same prompts, tok/s per stream:

| prompt | vLLM | vLLM + MTP k=3 | gcpu | gcpu + MTP k=3 |
|---|---|---|---|---|
| chat (3 prompts) | 133–136 | 189–249 | 131–140 | 191–235 |
| copy a passage | 132 | 277 | 141 | 299 |
| rename in code | 135 | 278 | 141 | 276 |

Random-prompt batches with MTP k=3, TP=2 (`tests/bench_throughput.py --tp 2`), end-to-end tok/s:

| batch | gcpu | vLLM |
|---|---|---|
| 1 | **334** | 316 |
| 8 | 933 | 1015 |
| 16 | **1750** | 1683 |
| 32 | **2662** | 2564 |
| 64 | 3431 | 3857 |

- gcpu uses 0.0 s of host CPU; vLLM uses 2.7-13 s.
- The cause of the batch-64 gap has not been measured. A suspect is that all of gcpu's collectives run on the custom all-reduce, which may be slower than NCCL for the large verify messages.

Every collective inside the loop runs on vLLM's custom all-reduce over NVLink; a guard refuses NCCL while capturing. Two of vLLM's collectives are rewritten exactly:
- The n-gram embedding's int8 all-reduce of FP8 table rows: each row has one owner, so the bytes are summed as int16 values widened to fp32.
- The MTP head's all-gathers: zero-padded shards are summed.

**Exactness.**
- **bf16 at TP=2 is token-identical to vLLM's greedy `generate`:** 64/64 on all three reference prompts. This needs each prompt prefilled in one chunk, as vLLM does. gcpu's default power-of-two chunks round differently and flip near-ties.
- **Speculation emits only the model's own greedy tokens.**
  - `tests/q4_tf_check.py` checks every emitted token's rank under vLLM teacher forcing.
  - Speculative runs show the same residuals as runs without speculation: rank 2, with FP8 log-prob gaps up to about 3.
- **The decode step is latency-bound** (`tests/q4_profile.py`).
  - A real batch-1 step takes 7.98 ms and is about 1,500 kernels.
  - gcpu's own overhead is about 0.1 ms per step.

**Speculation on a hybrid model has to follow vLLM's state scheme** (the bug found on the way):
- A spec-decode row writes the recurrent state after its i-th token to state block i, and the next step reads block `num_accepted - 1`.
- The short-convolution state is one sliding window that always lives in block 0, read at offset `num_accepted - 1`.
- So gcpu passes `num_accepted` per row and does not rotate blocks: rotating blocks leaves a stale conv window, and outputs stay fluent but wrong.
- With speculation on, decode steps run as spec rows with 0 drafts, the only path that applies the accepted offset.


### Prompt cache and KV page packing for the hybrid model (2026-12-09)

**Prompt cache (`--prompt-cache N`, on by default with 4 checkpoints).**
- **Why a checkpoint.** A recurrent state cannot be rebuilt from cached KV blocks, so the prefix cache was off for hybrid models. A SUBMIT now names a checkpoint, `ckpt`, the length of a prefix other requests will share. agentd sends its system + tools prompt; the OpenAI front end sends the leading system messages + tools.
- **Saving.** The prompt's prefill is cut there. After that chunk, the slot's state pages (column 0 of the 32 fixed groups, ~67 MB) are copied to one of N reserved checkpoints, which also pins the prefix's KV blocks.
- **Hitting.** A later prompt whose blocks match takes the cached KV blocks as any prefix hit does. It then gets the checkpoint's state copied into its own state pages and continues the prefill from there.
- **Where the copies run.** Two kernel nodes between `sched` and the model step: saves, then restores, so the two never race. The KV pool is one buffer of pages (a block id is a page holding all of its group's layers), so a copy is a page `memcpy`.
- **Preempted agents.** A preempted agent that comes back is re-prefilled from the checkpoint, not from token 0.
- **Measured on a 1,294-token prompt** (`tests/prompt_cache.py`):
  - time to first token 186–214 ms → 54–58 ms;
  - every later prompt that starts with the 1,270-token prefix hits its full blocks.

**KV page packing (`--kv-block 64`, the default with `vllm32`).** vLLM gives every cache group one page size. Here that is the Gated-DeltaNet state's 2.1 MiB. With vLLM's 16-token attention block, a page of the 22-layer MLA group holds about 0.37 MiB of data, and the rest is padding. With 64 tokens per block, the same 11,675 pages hold 747k tokens instead of 187k. Decode speed is unchanged (`tests/bench_throughput.py`, 1,024-token prompts):

| batch | block 16 | block 64 | block 64 + prompt cache |
|---|---|---|---|
| 1 | 124.6 tok/s | 124.7 tok/s | 124.6 tok/s |
| 8 | 670 tok/s | 652 tok/s | 648 tok/s |
| 32 | 1,836 tok/s | 1,745 tok/s | 1,833 tok/s |

**Many agents on one A100** (agentd, opencode trace tasks, 45 min limit):

| agents | KV block | prompt cache | tasks done | wall | turns/s |
|---|---|---|---|---|---|
| 64 (MTP 3) | 16 | off | 64/64 | 1,471 s | 0.40 |
| 64 (MTP 3) | 16 | on | 64/64 | 1,732 s | 0.36 |
| 64 (MTP 3) | 64 | off | 64/64 | 990 s | 0.62 |
| 64 (MTP 3) | 64 | on | 64/64 | **915 s** | **0.67** |
| 128 | 16 | off | 100/128 | 2,700 s | 0.37 |
| 128 | 16 | on | 122/128 | 2,700 s | 0.38 |
| 128 | 64 | off | 128/128 | 2,217 s | 0.52 |
| 128 | 64 | on | **128/128** | 2,193 s | **0.58** |

- **Most of the gain is the page packing.** On top of 64-token blocks, the prompt cache adds 8% (64 agents) to 12% (128 agents) turns/s. Its main effect is on time to first token. At 16-token blocks it does not help throughput: the KV pool is full, so cached blocks keep being evicted.
- **The 40-task correctness benchmark** (`bench/agentic`) with both changes passed 37/40. The earlier runs passed 33–36.
- **Exactness.** The engine is not run-to-run deterministic at temperature 0 on this model, with or without the cache: six identical requests gave six outputs. So "same output" is not a test here. On a strongly peaked prompt, the restored state gave the cold run's 48 tokens exactly.

### Qwen3-32B on 4×A100 (step 5)

Qwen3-32B (dense, 64 layers, 8 KV heads; bf16 weights 65 GB), tensor parallel over NVLink. TP is 4 at most here: it must divide the 8 KV heads, and GPUs 1 and 7 are used by others. Logs: `../logs/qwen32b/`.

**Plain decoding, gcpu vs vLLM's offline engine** (`bench_throughput.py`: B requests of 128 random prompt tokens at once, 256 output tokens each, greedy; tok/s end to end). All gcpu processes are SIGSTOPped during the runs.

| Batch | gcpu TP=4 | vLLM TP=4 | gcpu TP=2 | vLLM TP=2 | vLLM TP=1 |
|---:|---:|---:|---:|---:|---:|
| 1 | **73.3** | 71.7 | 43.9 | 43.5 | 24.1 |
| 8 | 529.5 | 530.5 | 330.9 | 331.0 | 179.3 |
| 16 | 975.9 | 980.7 | 624.9 | 629.8 | 341.3 |
| 32 | 1,742.7 | 1,766.1 | 1,119.8 | 1,131.4 | 650.4 |
| 64 | **3,400.1** | 3,111.6 | **2,236.9** | 1,986.7 | 1,135.0 |
| Engine host CPU per run | **0.0 s** | 21.9–32.1 s | **0.0 s** | 23.8–33.0 s | 11.6–15.9 s |

**Quantized weights** (official Qwen checkpoints; on A100 both run as weight-only Marlin kernels; gcpu, TP=2): FP8 decodes 67.9 tok/s at batch 1 (1.55× bf16) and 2,522 at batch 64; **AWQ int4 decodes 97.7 tok/s at batch 1 (2.2× bf16)** and 2,758 at batch 64. AWQ on 2 GPUs beats bf16 on 4 at batch 1. Quantization changes the model's numerics, so these are a speed/quality trade, not the reference.

**Speculative decoding on text tasks** (`bench_spec.py`; TP=4; chat template, greedy, natural EOS, up to 768 output tokens; c streams, each sending its next request when the previous one finishes). Per-request decode speed (tok/s after the first token, median over requests). vLLM runs its own n-gram or EAGLE-3 proposer with the same settings. The two engines' outputs differ slightly (bf16 numerics), so acceptance differs too. With one stream there are only 2 requests per task, so those cells are noisy.

| Task, streams | gcpu plain | vLLM plain | gcpu n-gram k=4 | vLLM n-gram | gcpu EAGLE-3 k=3 | vLLM EAGLE-3 | gcpu AWQ + EAGLE-3 | vLLM AWQ + EAGLE-3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| chat, 1 | 72.3 | 70.8 | 76.1 | 68.4 | 128.2 | 139.7 | 229.4 | 233.1 |
| chat, 4 | 68.8 | 69.1 | 76.2 | 68.9 | 144.8 | 133.3 | 220.0 | 230.1 |
| chat, 16 | 63.4 | 64.2 | 65.2 | 60.7 | 124.0 | 130.6 | 131.9 | 138.1 |
| summarize, 1 | 72.1 | 70.6 | 102.9 | 94.1 | 154.3 | 165.9 | 226.2 | 239.1 |
| summarize, 4 | 65.8 | 66.5 | 93.3 | 85.0 | 127.1 | 138.8 | 172.4 | 203.5 |
| summarize, 16 | 64.6 | 64.6 | 84.5 | 83.1 | 119.2 | 124.8 | 155.0 | 163.5 |
| edit, 1 | 72.2 | 70.7 | 179.8 | 168.2 | 185.6 | 188.5 | 292.4 | 293.0 |
| edit, 4 | 66.7 | 67.6 | 207.3 | 208.0 | 162.5 | 170.8 | 221.2 | 232.0 |
| edit, 16 | 60.3 | 61.0 | 171.4 | 165.4 | 129.0 | 146.3 | 128.2 | 137.6 |

- **Plain decoding:** gcpu and vLLM are equal per stream. **Time to first token under load** is much lower in gcpu: chat at 4 streams 39 ms vs 268 ms (with EAGLE-3), edit at 16 streams 44 vs 206 ms (plain), 65 vs 200 ms (EAGLE-3).
- **n-gram:** gcpu is ahead of vLLM's proposer in 8 of 9 cells (up to +11%). Draft acceptance is 18–24% for chat, 37–41% for summaries and 64–81% for edits.
- **EAGLE-3:** chat speed roughly doubles. Per request, gcpu is within −12% to +9% of vLLM; aggregate tok/s is within −5% to +2% (chat at 16 streams: 1,529 vs 1,541). Draft acceptance is 46–53% for chat, 60–62% for summaries and 69–72% for edits. Per step at one stream, the 3 draft replays take 1.1 ms and the verify step ~14.7 ms.
- **AWQ + EAGLE-3:** 230–290 tok/s for a single stream, within 0–7% of vLLM except summarize at 4 streams (−15%). There, AWQ's prefill is slower than bf16's (a 2,048-token step takes 210 ms vs 168), which stalls the decoding streams at every arrival.

**Exactness** (batch-invariant mode; tokens vs vLLM's own batch-1 `generate` at the same TP; 64 requests from 4 client processes with staggered arrivals; every gcpu process SIGSTOPped with 0 CPU ticks; cancel and corrupt-record checks pass):

| Model | TP | dtype | Speculation | Identical requests |
|---|---:|---|---|---:|
| Qwen3-32B | 2 | bf16 | none | **64/64** |
| Qwen3-32B | 2 | bf16 | EAGLE-3 k=3 (3,679 of 7,800 drafts accepted) | **64/64** |
| Qwen3-32B | 4 | bf16 | none (vLLM 0.32) | **64/64** |
| Qwen3-0.6B | 2 | fp32 | none / n-gram k=4 | 64/64 / 64/64 |
| Qwen3-0.6B | 1 | bf16 | none / n-gram k=4 | 64/64 / 64/64 |

**TP=4 needs a vLLM 0.32 reference.** Against vLLM 0.19 the same test gives 29/64, with every first difference at a
near-tie (top-2 gap of 0.25 or less). gcpu sums the four ranks with vLLM's custom all-reduce: ranks 0, 1, 2, 3 in fp32,
rounded once, at every message size. In batch-invariant mode vLLM 0.19 uses NCCL instead, which rounds to bf16 after every
step in an order that depends on the message size. vLLM 0.32 keeps the custom all-reduce there. At TP=2 both methods give
the same sum.

**Both sides must be compiled the same way.** The reference and the engine compile the model separately. By default the
PyTorch compiler times several matmul kernels and keeps the fastest, and the candidates round differently, so the tokens
depend on which ones win. `acceptance.py` therefore chooses kernels without timing them (`TORCHINDUCTOR_DETERMINISTIC=1`,
`VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE=0`) and uses its own compile cache. On A100, with the same prompts:

| Compared (Qwen3-32B, TP=4, vLLM 0.32) | Identical requests |
|---|---:|
| reference and gcpu, two runs from empty caches, chosen without timing | 64/64 (all four) |
| vLLM with timed kernels, compiled twice | 55/57 |
| vLLM with timed kernels vs. chosen without timing | 34/64 |

Every first difference is at a near-tie (top-2 gap of 0.25 or less).

An [independent test on H100](../docs/H100_RESULTS.md) confirms it: 36/64 and 41/64 before this change, 64/64 after it.

Bugs found on the way:
- vLLM keys its compile cache by `parallel_config.rank`, which the adapter left at 0, so a rank loaded another GPU's compiled code. The adapter now sets each rank's own.
- An unused conditional handle makes `cudaGraphInstantiate` fail.
- A system-scope fence executed by every thread of a 4,096-block sampling kernel cost 800 µs per step.
- The planner's per-request acceptance estimate could switch speculation off for good.

Regressions on the new engine: agent mechanisms 15/15, RDMA mechanisms 10/10.

### CPU flat under load (step 4 acceptance)

**Test** (`tests/cpu_flat.py`, Llama-3.1-8B-Instruct, bf16, one A100): closed-loop chat clients at concurrency 1, 4, 16 and 64, 20 s per level, in 8 client processes.
- Each request: a shared system prompt and a unique ~250-word document (~420 tokens), exactly 128 output tokens streamed as text (EOS ignored, so both engines do the same work). The next request is sent as soon as one finishes.
- **gcpu:** the clients tokenize and detokenize themselves and reach the engine only over RDMA through `gcpu-rdma`. **The boot process and `gcpu-rdma` are SIGSTOPped for the whole measurement.**
- **vLLM:** `vllm serve` (OpenAI API, same model, 64 sequences, prefix caching) with HTTP chat clients. Its server does the chat template, tokenization and detokenization, as deployed.
- **Server CPU** = CPU time of the server's processes (all threads and children) over the level's window, divided by the window.

| Concurrency | tok/s gcpu / vLLM | **server CPU, cores** gcpu / vLLM | TTFT p50 (ms) | TTFT p95 | ITL p50 | ITL p95 | ITL p99 | client CPU s |
|---:|---|---|---|---|---|---|---|---|
| 1 | 92 / 89 | **0.00 / 1.21** | 39 / 43 | 42 / 44 | 10.6 / 10.7 | 10.7 / 11.1 | 11 / 32 | 2.4 / 0.4 |
| 4 | 342 / 340 | **0.00 / 1.26** | 74 / 92 | 75 / 100 | 10.8 / 10.8 | 10.9 / 11.3 | 37 / 32 | 9.6 / 1.6 |
| 16 | 1127 / 1127 | **0.00 / 1.37** | 80 / 193 | 175 / 298 | 11.5 / 11.5 | 38.2 / 12.6 | 69 / 35 | 19.6 / 4.3 |
| 64 | 2471 / 2417 | **0.00 / 1.49** | 257 / 491 | 815 / 886 | 16.1 / 16.1 | 75.5 / 49.3 | 136 / 134 | 20.9 / 7.7 |

- **The acceptance is met.** gcpu's server CPU is **0.00 s at every load**: both processes were stopped, and tokens kept flowing at up to 2,471 tok/s. `vllm serve` uses 1.21 cores even at concurrency 1 (its engine core loop and API server), rising to 1.49 at 64.
- **Throughput:** equal or higher (1.00–1.04×).
- **Time to first token:** lower at every level (−8% to −58% median).
- **ITL p95 is worse at concurrency 16 and 64** (38 vs 13 ms, 76 vs 49 ms; p99 equal at 64). This is the trade-off noted in step 3: gcpu starts prefills sooner, and decode rows ride along in those longer mixed steps.
- **The text work moved to the clients.** gcpu's clients use more CPU: tokenization, detokenization, and polling their lane every ~100 µs. Server plus clients is still less than vLLM's server alone (20.9 s against 40.3 s in total at concurrency 64).
- **Setup limits.** The clients ran on the same host and reached the engine through the NIC (RoCE loopback on the ConnectX-6 Dx, 25 Gb/s). No second machine was available.

### Agent workload over RDMA (step 4)

The step-3 agent corpus (`tests/agents.py --transport rdma`): the agent client reaches the engine only through the NIC, with the boot process and `gcpu-rdma` both SIGSTOPped. Llama-3.1-8B, 24,576 KV blocks for every run:

| Run | tok/s | resume TTFT p50 / mean / p95 / p99 (ms) | ITL p50 / p95 / p99 (ms) | engine CPU s |
|---|---:|---|---|---:|
| gcpu, shared memory (step 4 build) | 296.3 | 37.3 / 44.0 / 79.7 / 90.9 | 13.60 / 20.99 / 33.12 | 0.0 |
| **gcpu, RDMA** | **295.2** | **37.5 / 44.3 / 80.4 / 100.4** | 13.62 / 20.99 / 33.27 | **0.0** |
| gcpu, step 3 (shared memory, one ring) | 295.9 | 38.5 / 45.0 / 79.9 / 91.0 | 13.6 / 21.0 / 33.3 | 0.0 |
| vLLM `AsyncLLM` (step 3) | 294.4 | 58.0 / 62.7 / 112.3 / 117.3 | 13.66 / 21.02 / 29.77 | 93.8 |

Qwen3-8B over RDMA (20,480 blocks): **285.6 tok/s** (1.002× vLLM's 285.0), resume TTFT p50 / mean / p95 / p99 **37.4 / 44.2 / 80.5 / 103.7 ms**, against vLLM's 60.1 / 63.8 / 113.6 / 124.3 (−38% / −31% / −29% / −17%). Engine CPU 0.0 s, against vLLM's 93.5. Shared memory in step 3: 286.1 tok/s, 38.2 / 44.2 / 76.7 / 99.4 ms.

**Over RDMA, the agent workload runs as fast as over shared memory** (throughput within 0.4%, median TTFT within 0.2 ms).

**What the transport adds** (`tests/rdma_latency.py`, Qwen3-0.6B, idle engine, 4-token prompts, 1 output token, 2 × 300 requests per transport):

| | shared memory | RDMA |
|---|---:|---:|
| `submit()` call, p50 / p99 | 27 / 34–39 µs | 33 / 40–46 µs |
| empty `poll()` (one NIC round trip for RDMA), p50 | 0.6 µs | 6.2 µs |
| submit → token, p50 | 2,887 µs | 2,812 µs |

- The submit call is mostly Python building the record. RDMA adds ~5 µs: two one-sided WRITEs, acknowledged.
- End to end, RDMA was not slower. One likely reason is that the shared-memory client spins on cache lines the GPU also reads.
- Raw loopback latency of the NIC (perftest): a 64-byte WRITE takes 1.95 µs one way, a 2 KB READ 2.7 µs.

### Exactness and mechanisms (step 4)

- **Exactness over RDMA** (`tests/acceptance.py --transport rdma --batch-invariant`, Llama-3.1-8B):
  - **64/64** requests identical to vLLM's batch-1 `generate`;
  - 4 client processes connected only through the NIC, with the boot process and `gcpu-rdma` both stopped (0 CPU ticks each);
  - cancellation and corrupt-record rejection work over RDMA too.
  - Over shared memory on the step-4 build: also 64/64.
- **RDMA mechanism tests** (`tests/rdma_mech.py`): **10/10 pass.**
  - Handshake: a wrong secret is refused; with every lane taken, the next client is refused; a disconnected client's lane is freed and reused.
  - Isolation: the NIC refuses a READ of the next lane's ring and a WRITE to the control page (remote access error).
  - Per-lane backpressure: a client that stops reading fills its own ring, and its requests pause. Another client's 4 requests finish in 85 ms meanwhile, and the slow client later receives all 1,200 tokens in order.
  - Record landing: a record whose bytes land 0.5 ms after its tail is waited for and served. A tail whose record never lands is rejected after 2.9 ms, and the lane keeps working.
  - Both server processes frozen: a connected client is served, with 0 CPU ticks on the server.
- **Smoke** (`tests/rdma_smoke.py`): 3 rounds × 6 chat prompts over RDMA are token-identical to the same prompts over shared memory.
- **Regressions on the step-4 build:**
  - agent mechanism tests 15/15;
  - the HF adapter (Qwen3-0.6B, fp32) is still 64/64 identical to HF `generate`;
  - step-2 burst throughput unchanged: 94.4 / 715 / 1,346 / 2,294 / 3,655 tok/s at batch 1 / 8 / 16 / 32 / 64, against 94.0 / 715 / 1,347 / 2,290 / 3,667 in step 3.
  - On the burst benchmark the batch-32 median first token moved from 173 to 205 ms. Its 32 prompts are equal, so the median sits on the planner's step boundary; the last first token moved from 304 to 298 ms.

### Agent workload: gcpu vs vLLM (step 3)

**Workload:** gcpu's own PFM26 mixed-agent corpus (`tests/agents.py`, same construction and seeds as the original
`tools/benchmark_pfm20_agentic_splice.py`):
- four cases: 8 agents × 2,048-token context, 16 × 8,192, 8 × 15,900, 32 × 4,096;
- each case twice (identical inputs);
- a base turn of one token, then 3 tool turns. Each agent gets a 31/63/127-token tool result after a random 1–500 ms tool latency and generates 64 tokens (greedy, EOS ignored);
- agents are served in waves of 8 ordered by tool latency;
- 24,704 generated tokens per engine.

**vLLM:** `AsyncLLM`, the engine behind `vllm serve` (EngineCore in its own process, async scheduling), with automatic prefix caching. Each turn is a new request with the full history, the usual way agents are served. Token budget 8,192, 32 sequences.

**gcpu:** each agent is one request: `submit(park=True)`, then `resume(tool result)` per turn, then `cancel`. Token budget 8,192, 32 slots; the boot process was **SIGSTOPped for the whole run**.

**Both engines:** the same KV size (24,576 blocks of 16 tokens for Llama, 20,480 for Qwen3), bf16, default (not batch-invariant) kernels.

**Harness change from the original:** both engines run on their own while the client waits for tool latencies. In gcpu's original harness, vLLM was stepped by the client thread, which slept between a wave's arrivals before stepping, so its early arrivals waited.

| Model | Engine | weighted tok/s | resume TTFT p50 | mean | p95 | p99 | ITL p50 / p95 / p99 | engine host CPU |
|---|---|---:|---:|---:|---:|---:|---|---:|
| Llama-3.1-8B-Instruct | vLLM (run A / B) | 294.9 / 294.4 | 55.8 / 58.0 ms | 62.2 / 62.7 | 111.3 / 112.3 | 120.3 / 117.3 | 13.7 / 21.0 / 29.7 ms | 93.8 s |
| | **gcpu** (run A / B) | **295.9 / 295.8** | **38.5 / 38.7 ms** | **45.0 / 45.4** | **79.9 / 80.0** | **91.0 / 100.3** | 13.6 / 21.0 / 33.3 ms | **0.0 s** |
| Qwen3-8B | vLLM | 285.0 | 60.1 ms | 63.8 | 113.6 | 124.3 | 14.2 / 22.4 / 30.6 ms | 93.5 s |
| | **gcpu** | **286.1** | **38.2 ms** | **44.2** | **76.7** | **99.4** | 14.2 / 22.4 / 34.0 ms | **0.0 s** |

- **Throughput: 1.003–1.005× vLLM** (goal: ≥ vLLM).
  - The corpus is dominated by long prefills (both engines are compute-bound there; the second repetition hits the prefix cache in both) and small-batch long-context decode (memory-bound). Neither engine can do much better.
- **Resume TTFT: −31 to −36% at the median, −28 to −31% mean, −28 to −32% at p95, −14 to −24% at p99.**
- **ITL p99 is 11–12% higher** (p50 and p95 equal). This is the cost of the planned batching: agents that start decoding early ride along in the later, larger prefill steps of their burst.
- **Tokens:** 87–92% identical between the engines, as expected for bf16 with dynamic batching (gcpu's original report: 89.7%). Exactness is tested separately below.
- **Where the TTFT gain comes from, measured step by step** (Llama run logs):
  - The prefix cache and parking alone gave parity at the median (56 vs 56 ms): vLLM's prefix caching also avoids recomputing the history.
  - **Arrival coalescing** (a burst of up to 8 tool results arriving within ~0.5 ms shares one step instead of one step for the first arrival and a second, larger one for the rest) and **finer mixed graphs** (32–8,192 tokens instead of 128–8,192: less padding) cut the mean from 57 to 49 ms and p95 from 96 to 74 ms.
  - **Cost-planned batching** cut the median from 55 to 38 ms (the mean to 45 ms; p95 went from 74 back to 80 ms, the usual shortest-first trade).
- **Prefix cache in the Llama run:** 813k prompt tokens looked up, 407k found cached (the second repetition of every case), 27k blocks published, 1.6k deduplicated, 2.6k evicted.

**Cost of planning on the plain throughput benchmark** (step 2's workload, gcpu prefix cache off because vLLM ran without one):

| Batch (Llama-3.1-8B) | vLLM tok/s | gcpu step 2 | gcpu step 3 | step 3 ratio | first token p50, step 2 → 3 | last first token, step 2 → 3 |
|---:|---:|---:|---:|---:|---|---|
| 1 | 92.8 | 93.7 | 94.0 | 1.013 | 15.9 → 16.7 ms | 15.9 → 16.7 ms |
| 8 | 715.2 | 715.4 | 715.3 | 1.000 | 88 → 72 ms | 88 → 89 ms |
| 16 | 1,351.5 | 1,349.4 | 1,347.2 | 0.997 | 148 → 104 ms | 148 → 157 ms |
| 32 | 2,310.4 | 2,299.8 | 2,289.8 | 0.991 | 286 → 173 ms | 286 → 304 ms |
| 64 | 3,720.7 | 3,708.0 | 3,666.8 | 0.986 | 512 → 329 ms | 512 → 594 ms |

The planner trades up to 1.4% of burst throughput for a 20–36% lower median time to first token. At batch 64, part of the cost is graph granularity: the second planned step spills from the 4,096-token graph into the 6,144 one. All points stay within 1.5% of vLLM (step 2 acceptance: 5%).

### Agent exactness (step 3)

**Test** (`tests/agents.py` + `tests/agent_ref.py`): the agent workload, smaller (Qwen3-0.6B; 8 agents × 1,024 and 4 × 2,000 tokens; 3 turns of 32 tokens; each case twice), with batch-invariant kernels on both sides. Every turn gcpu served, base turn and each resume, is compared with vLLM's batch-1 `generate` on the same full history, recomputed from scratch with prefix caching off.

| Run | Turns identical to vLLM batch-1 | What gcpu did on the way |
|---|---|---|
| **fp32**, ample KV | **96/96** | KV kept across turns; 2nd repetition served from the prefix cache (16k tokens), 240 dedups |
| **fp32, tight KV** (400 blocks: about 4 agents) | **96/96** | **58 preemptions, ~5,000 evictions**: preempted agents recovered part of their context from the cache and recomputed the rest |
| bf16, ample KV | 88/96 | the differences (4 per repetition, the same in both) are one-bf16-step near-ties: gcpu's token is 0.125 logprob behind vLLM's top choice |

**The bf16 differences come from prefill chunking, which vLLM's batch-invariant mode does not cover.**
- vLLM alone, batch 1: prefilling a 1.5–3k-token prompt in 512-token chunks instead of at once changes the 64-token output for **2 of 6 prompts**.
- vLLM alone, batch 1: re-prefilling 32 decoded tokens reproduces the decoded continuation 6/6, so decode-computed KV is not the issue.
- An agent's resume is by nature a continuation chunk of its history, so bf16 near-ties can flip. In fp32 there are no such near-ties, and every turn matches.

**Mechanism tests** (`tests/agent_mech.py`, engine frozen): **18/18 pass** (B300, Qwen3-0.6B).
- **API:** RESUME of a request that isn't parked is rejected (NOT_PARKED); a duplicate live id is rejected (DUPLICATE); a context overflow is rejected (TOO_LONG) and the request stays parked and resumes normally after; cancel works on a parked and on a running request; no KV block leaks.
- **Clients that leave:** a client that closes with a parked and a running request leaves neither; the lane's next client reuses its ids and cannot resume its parked request; a client killed with SIGKILL holds its requests until the next client connects, which frees them.
- **Ordering:** a priority-1 request gets the first token among 10 despite 8 long prompts ahead of it; a normal one waits behind the backlog; EDF serves the earliest deadline first.
- **Preemption:** with KV for about 3 agents, 5 parked agents trigger preemptions, and the preempted agents produce exactly the tokens they produce with ample KV (fp32).

**Step 2 regression on the final build:** Llama-3.1-8B and OLMoE-1B-7B are still **64/64** identical to vLLM's batch-1 `generate` (bf16, batch-invariant) with the boot process stopped (0 CPU ticks); the HF adapter is still 64/64 vs HF `generate` in fp32.

### Correctness: identical tokens to vLLM's own `generate` (step 2)

**Setup** (`tests/acceptance.py --adapter vllm --batch-invariant`):
- 64 requests from 4 separate client processes, with no CUDA in any of them;
- half the requests arrive at t=0, the rest staggered over 2 s;
- prompts of 6–1,038 tokens, up to 256 new tokens;
- 32 slots;
- the boot process was **SIGSTOPped for the whole run**.

**Reference:** vLLM's `LLM.generate`, one request at a time, so each request is run on its own. Both sides run with `VLLM_BATCH_INVARIANT=1`, so the comparison is exact in bf16.

| Model | Tokens identical to vLLM `generate` | Boot process during serving | Cancel / corrupt record | Boot: load / capture |
|---|---|---|---|---|
| Qwen3-0.6B | **64/64** | stopped (`T`), **0 CPU ticks** | ok / ok | 17 s / 0.3 s |
| Llama-3.1-8B-Instruct | **64/64** | stopped, 0 ticks | ok / ok | 21 s / 0.6 s |
| Qwen3-8B | **64/64** | stopped, 0 ticks | ok / ok | 22 s / 0.6 s |
| OLMoE-1B-7B (MoE: 64 experts, top-8) | **64/64** | stopped, 0 ticks | ok / ok | 15 s / 0.3 s |
| Qwen3-0.6B fp32, **HF adapter**, vs HF `generate` | **64/64** | stopped, 0 ticks | ok / ok | 4 s / 0.7 s |

**What this covers.** gcpu batches the requests dynamically, and every request still produces exactly vLLM's batch-1 tokens. That covers:
- mixed steps that pack several prompts with decode rows;
- prompts split across steps;
- requests joining and leaving;
- KV block reuse;
- cancellation.

**vLLM's batch-invariant mode is not fully invariant on A100 in vLLM's own scheduler.**
- Run all at once, vLLM's batched output agrees with its own batch-1 output on only **37/64** requests.
- Two all-at-once runs agree 64/64, so vLLM itself is deterministic.
- gcpu's batched output matches vLLM's batch-1 output **64/64**.
- The per-request batch-1 output is therefore the reference.

**Without batch-invariant mode,** batched bf16 differs from batch 1 at near-ties, in every engine. Step 1 measured this: margins ≤ 0.25; gcpu and HF had the same error against fp32.

### Throughput: gcpu vs vLLM (step 2)

**Workload** (`tests/bench_throughput.py`): B requests submitted at once, random 128-token prompts, exactly 256 output tokens each, greedy.

**Baseline:** vLLM's offline engine `LLM.generate`. This is the same engine as `vllm serve` without the HTTP layer, so it is a harder baseline. It runs with its defaults: torch.compile, its own full + piecewise CUDA graphs, chunked prefill with an 8,192-token budget, asynchronous scheduling.

**gcpu:**
- the same budget: mixed graphs of 128–8,192 tokens;
- decode buckets 1, 2, 4, 8, 16, 24, …, 64;
- the boot process SIGSTOPped.

| Batch | Llama-3.1-8B vLLM → gcpu (tok/s) | ratio | Qwen3-8B vLLM → gcpu | ratio | OLMoE-1B-7B vLLM → gcpu | ratio |
|---:|---|---:|---|---:|---|---:|
| 1 | 92.8 → 93.7 | 1.010 | 92.3 → 92.1 | 0.998 | 357 → 360 | 1.009 |
| 8 | 715 → 715 | 1.000 | 706 → 703 | 0.997 | 1,359 → 1,355 | 0.997 |
| 16 | 1,352 → 1,349 | 0.998 | 1,333 → 1,327 | 0.995 | 2,148 → 2,083 | 0.970 |
| 32 | 2,310 → 2,300 | 0.995 | 2,416 → 2,403 | 0.995 | 3,671 → 3,677 | 1.002 |
| 64 | 3,721 → 3,708 | 0.997 | 4,213 → 4,185 | 0.993 | 5,861 → 5,844 | 0.997 |

- **Throughput is within 1% of vLLM everywhere except OLMoE at batch 16 (3%).** That one is a property of the batch-16 step itself, not of loop overhead: batches 8 and 32 are at parity. It is not yet explained.
- **Time until the whole batch has its first token** matches within a few percent, for example 507 ms (vLLM) vs 512 ms (gcpu) for 64 Llama prompts.
- **Host CPU during the measured runs:**
  - vLLM's processes used **3.3–5.2 CPU-seconds per run**: its scheduler loop keeps a core busy;
  - **gcpu's engine host process used 0.0**: it was stopped.

**Two fixes got here:**
- **Admission** used to take only 8 requests per iteration, so a burst trickled into mostly-padded mixed steps. That cost 12% at batch 64.
- **The sampler** used one thread block per row and was bound by memory latency, about 60 µs per step. It now uses 16 blocks per row.

### Step 1 results (HF adapter, kept for reference)

With prefill handling one request at a time:
- **fp32:** 64/64 identical to HF `generate`.
- **Throughput (8B bf16):** 362–391 tok/s.

The HF adapter now uses the same mixed-step scheduler. Per-graph cost with HF's ~2,300 small kernels per step is about 10.7 ms for decode at B=1 on Qwen3-0.6B, so vLLM's adapter is the fast path.

## Known limits

- **At most 256 rows per step** (decode buckets up to 256; 1024 logits rows with drafts) and 256 requests in flight
  (`--slots`): the scheduler gives each slot and each row one of its 256 threads. The default buckets stop at 32; pass
  `--decode-buckets ...,128,256` for large batches.
- **KV is reserved per turn** (history + `max_new`) by default, so a request that may write 8192 tokens holds 8192
  tokens of KV from its start. `--kv-chunk N` (boot and `gcpu_serve`; `GCPU_KV_CHUNK`) gives KV N tokens at a time
  instead: when the pool is short, an idle parked agent gives its KV up first, else the running request scheduled
  last waits with its history and later continues from the prefix cache (same tokens: the sampling noise is keyed by
  position). Qwen3-0.6B on B300, 64 requests of up to 2048 tokens in a small pool: 7,648 -> 12,589 tok/s, slowest
  first token 3.5 s -> 13 ms. On a recurrent-state model (Qwen3.5, Qwen4) a preempted request restarts from its last
  prompt-cache checkpoint, as a preempted parked agent does: Qwen3.5-0.8B, 64 requests in a small pool, 3,503 ->
  10,410 tok/s, slowest first token 11.4 s -> 22 ms (317 preemptions; two such runs give the same tokens for 248 of 256
  answers; the model is not batch-invariant, so they differ from the run without chunks as other batch shapes do).
  Without memory pressure it can cost a few percent: on Qwen4 (MTP 3, 64 requests, a fresh pool) steps took 3-5%
  longer with 64-token chunks, the requests' KV pages interleaved instead of contiguous; with 512-token chunks the
  gap was inside run-to-run noise (two identical runs differ by 3%), so a roomy pool can take large chunks. Not yet
  for tensor parallel.
  A request that needs more than the whole KV is rejected.
- **The prefix cache works at block granularity** (16 tokens; 64 for Qwen4 with `--kv-block 64`): a shared prefix that ends mid-block shares only its full blocks.
- **Planned batching optimizes time to first token,** not ITL: ITL p99 is 11–12% higher than vLLM's on the agent workload, and burst throughput up to 1.4% lower.
- **One KV-cache group with the `vllm` adapter.** Hybrid attention or Mamba models need several, so vLLM's hybrid KV manager is disabled there. Sliding-window layers then keep their full context, which is correct but uses more memory. The `vllm32` adapter does handle per-group block tables (Qwen4: 33 groups); its known limits are listed below.
- **Hybrid models (`vllm32`):**
  - the prefix cache needs a checkpoint: a hybrid prefix hit is only as long as the longest checkpointed prefix
    (`ckpt` on a SUBMIT; agentd and the OpenAI front end send the system + tools prefix). See "Prompt cache" above;
  - prefill rows need exact graph sizes, so long prompts take several chunk steps;
  - MTP drafts use the full-vocabulary LM head (0.57 ms of a 0.98 ms draft replay).
- **Sampler:** greedy, temperature (Gumbel-max: the same seed and prompt give the same draws), top-k (k ≤ 64) and top-p (over the 64 most likely tokens). There are no penalties or logprobs yet.
- **Tensor parallel only** (no pipeline or expert parallelism), on one host with NVLink between every pair of GPUs (vLLM's custom all-reduce needs it). Tested at TP=2 and TP=4.
- **TP=4 is not bit-identical to vLLM's batch-1 reference in bf16.** vLLM's one-stage and two-stage custom all-reduce add the four ranks in different orders, and which one runs depends on the message size, so batch composition can change rounding. With two ranks, addition order does not matter (a+b = b+a), so the exactness tests run at TP=2.
- **Speculation:**
  - greedy drafts only (the target still samples exactly, at any temperature);
  - one EAGLE-3 head tested (Qwen3-32B's);
  - a request's draft KV at the end of a turn that is later resumed is approximate, which only affects acceptance;
  - drafts are capped at 7 per row.
- **Tokenization happens in the client:** the rings carry token ids (`gcpu_core.text` does it for Python clients).
- **The GPU loop polls the lanes when idle,** in 50 µs windows. **Clients poll too:** a remote client reads its lane with one RDMA READ per poll (~6 µs). The GPU cannot push to a client: that needs the NIC's doorbell page mapped into the GPU, a driver option an admin must set.
- **RDMA was tested over loopback only:** clients on the same host, through the NIC. No second machine was available. A remote client also crosses the wire (~1–3 µs per operation on 25 GbE).
- **No GPUDirect:** the rings stay in pinned host memory (see step 4 above). This does not cost CPU.
- **Security of the RDMA path:**
  - a per-start secret (file mode 0600) gates the handshake, which listens on 127.0.0.1 unless `--listen` says otherwise;
  - the NIC confines each client to its own lane's memory;
  - RoCE traffic is not encrypted.
- **Lanes:** at most 64 clients per engine, one lane each. A lane is freed when its client disconnects (shared memory: `close()`, or the next client's connect after a crash; RDMA: by `gcpu-rdma`). While `gcpu-rdma` is stopped, a disconnected client's lane stays taken; other lanes are unaffected. A dead local client's lane stays taken until another client connects. A SUBMIT that finds no free slot waits in order within its own lane.
- **Boot time:** the first boot of a model includes torch.compile, ~10–20 s. Later boots use the compile cache.

## Run it

```bash
./build.sh                                                     # nvcc 12.8, sm_80
PY=../venv-vllm/bin/python                                     # vLLM 0.19.0 venv (lives on the local RAID)
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. $PY -m gcpu_core.boot --model /path/to/hf/model --shm gcpu0 &   # prints READY
CUDA_VISIBLE_DEVICES= PYTHONPATH=. $PY tests/client_smoke.py gcpu0 /path/to/hf/model       # any process, no GPU
$PY tests/smoke.py --gpu 2 --model /path                       # boot + smoke client + stop
CUDA_VISIBLE_DEVICES= $PY tests/acceptance.py --model /path --batch-invariant --gpu 2 --tag x   # exactness + freeze
$PY tests/bench_throughput.py --engine gcpu --model /path --gpu 2 --tag x          # and --engine vllm for the baseline
$PY tests/agents.py --engine gcpu --model /path --gpu 2 --kv-blocks 24576 --tag x   # agent corpus; --engine vllm too
$PY tests/agents_compare.py ../logs/step3/agents_x_gcpu.json ../logs/step3/agents_x_vllm.json
VLLM_BATCH_INVARIANT=1 $PY tests/agents.py --engine gcpu --dtype float32 --model /path --cases 8x1024,4x2000 \
    --decode 32 --max-model-len 4096 --max-seqs 16 --kv-blocks 400 --tag exact --gpu 2      # then:
VLLM_BATCH_INVARIANT=1 $PY tests/agent_ref.py --run ../logs/step3/agents_exact_gcpu.json --gpu 3
$PY tests/agent_mech.py --model /path --gpu 2
# step 5: Qwen3-32B, tensor parallel and speculative decoding
CUDA_VISIBLE_DEVICES=2,3,4,5 PYTHONPATH=. $PY -m gcpu_core.boot --model /path/Qwen3-32B --tp 4 --shm q32 \
    --spec-draft /path/Qwen3-32B-speculator.eagle3 --spec-k 3 &     # or --spec-ngram 4; or neither
$PY tests/bench_spec.py --engine gcpu --model /path/Qwen3-32B --gpu 2,3,4,5 --tp 4 --spec 3 --draft /path/eagle3 --tag x
$PY tests/bench_spec.py --engine vllm --model /path/Qwen3-32B --gpu 2,3,4,5 --tp 4 --spec 3 --draft /path/eagle3 --tag x
$PY tests/acceptance.py --model /path/Qwen3-32B --batch-invariant --gpu 0,6 --tp 2 --boot-extra "--spec-draft /path/eagle3" --tag x
$PY tests/bench_throughput.py --engine gcpu --model /path/Qwen3-32B-AWQ --gpu 0,6 --tp 2 --tag x
# step 4: remote clients over RDMA (libibverbs; an RDMA NIC with an active port)
gcpu_core/gcpu-rdma --shm gcpu0 &                              # prints RDMA_READY; endpoint file /dev/shm/gcpu0.rdma
PYTHONPATH=. $PY -m gcpu_core.text --endpoint /dev/shm/gcpu0.rdma --model /path "Explain RDMA in one sentence."
$PY tests/rdma_smoke.py --model /path --gpu 2                  # shm vs RDMA tokens, servers frozen
$PY tests/rdma_mech.py --model /path --gpu 2                   # handshake, isolation, per-lane backpressure, records
$PY tests/cpu_flat.py --engine gcpu --model /path --gpu 3      # and --engine vllm (vllm serve) for the baseline
$PY tests/agents.py --engine gcpu --transport rdma --model /path --gpu 3 --kv-blocks 24576 --tag x
CUDA_VISIBLE_DEVICES= $PY tests/acceptance.py --model /path --batch-invariant --gpu 2 --transport rdma --tag x
```
