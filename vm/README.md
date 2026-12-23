# rvvm: a small many-hart RV32IMA emulator for GPUs (with a JIT)

A standalone replacement for gcpu's RISC-V VM, written for the direction agreed in
`SIMPLIFY_PLAN.md`: the VM is out of the inference hot path, and on the GPU it runs **many
independent harts** (sandboxes) at once. About 2,000 lines of C++/CUDA plus a thin Python
wrapper. Nothing in `src/gcpu-agent-computer` was modified; it is used read-only as a reference.

```
src/rv.h        guest ABI, 8-byte micro-op format, RV32IMA+Zicsr decoder (host, device and NVRTC)
src/exec.h      semantics of one micro-op + syscalls, shared by the CPU tier, GPU interpreter and JIT fallback
src/ref.cpp     independent reference interpreter (decodes raw bits every step; shares no code with exec.h)
src/vm.cpp      ELF loading, hart initialisation, multi-threaded CPU tier
src/gpu_rt.h    device batch layout (structure of arrays), per-hart accessor, output rings
src/gpu.cu      GPU interpreter kernels + batch runner (also drives the JIT)
src/jit.cpp     whole-program RV32 -> CUDA C translator, NVRTC compile, cubin cache
src/main.cpp    `rvvm` command line;  src/capi.cpp + python/rvvm.py: C API and ctypes wrapper
guests/         benchmark programs (C, built with zig's clang for rv32im) + native host builds
tests/          riscv-tests runner, differential fuzzer, gcpu cross-check, Python test
bench/          benchmark driver
```

## Build and run

Needs CUDA 12.x (`nvcc`, NVRTC, driver API). Guest programs need a RISC-V C compiler; there is
none on this box, so the build scripts use zig 0.13's clang (`/opt/gcpu-data/tools/`,
338 MB, no system install).

```sh
make                         # build/rvvm and build/librvvm.so (sm_80; ARCH=... to change)
guests/build.sh              # guest ELFs + native host builds of the C benchmarks
tests/build_riscv_tests.sh   # official riscv-tests (rv32ui/um/ua) against tests/env/riscv_test.h

CUDA_VISIBLE_DEVICES=6 build/rvvm run --tier jit --harts 65536 --ram 128K guests/build/qsort.elf
build/rvvm run --tier cpu --harts 8 --print guests/build/sieve.elf          # print each hart's stdout
build/rvvm run --tier gpu --mode 1 --harts 4096 a.elf b.elf --assign block   # several programs in one batch
build/rvvm disasm guests/build/crc32.elf                                     # micro-op listing

# checks and benchmarks (plain python3; xcheck_gcpu.py needs gcpu's venv and nvcc on PATH)
python tests/run_riscv_tests.py --out ../logs/vm/riscv_tests.json   # 61 official tests x 7 tier configurations
python tests/fuzz.py --rounds 8 --seed 11 --out ../logs/vm/fuzz.json  # differential fuzzing, all tiers
python tests/xcheck_gcpu.py                                           # same binaries on gcpu's machine
python tests/test_python.py                                           # Python wrapper
python bench/run_bench.py --out ../logs/vm/bench.json && python bench/report.py ../logs/vm/bench.json
```

Options: `--tier ref|cpu|gpu|jit`, `--harts N`, `--ram SIZE` (per hart), `--budget N` (exact
per-hart instruction limit), `--reps R` (input word for the benchmarks), `--mode 0|1`
(interpreter), `--jit-mode 0|1|2`, `--layout 0|1`, `--block T`, `--slice N`, `--ring BYTES`,
`--results FILE` (per-hart JSON lines: status, exit, pc, cause, retired count, registers, stdout),
`--outputs FILE` (per-hart `hart exit stdout-hex`). The last stdout line is a JSON summary with
a digest over every hart's final state, used to compare tiers.

Python:

```python
import sys; sys.path.insert(0, "vm/python"); import rvvm
b = rvvm.Batch(ram_size=128 << 10)
p = b.add_program("vm/guests/build/qsort.elf")
for i in range(10000):
    b.add_hart(p, input=(1).to_bytes(4, "little"))      # per-hart input bytes
res = b.run(tier="jit")                                 # list of HartResult(status, exit_code, icount, pc, cause, tval, regs, stdout)
```

## Guest ABI

* ISA: RV32I + M + A (LR/SC with a real reservation, all AMOs) + Zicsr subset + FENCE/FENCE.I.
  No compressed instructions, no F/D, no privileged modes or traps.
* Memory: each hart has its own RAM `[0, ram_size)` (configurable, default 1 MiB). ELF `PT_LOAD`
  segments are copied in; RAM is otherwise zero. Misaligned loads/stores inside RAM are allowed
  (emulated). `0x10000000` is an gcpu-compatible UART: a byte store at +0 goes to stdout, a load
  at +5 returns 0x20. Any other access outside RAM stops the hart with a fault.
* Entry: `pc` = ELF entry, `a0` = hart index, `a1`/`a2` = address/length of this hart's input
  bytes (placed at the top of RAM), `sp` = 16-byte aligned, just below the input. Other registers 0.
* `ecall` (number in `a7`, Linux-compatible where it exists): `93`/`94` exit(`a0`); `64`
  write(fd 1|2, buf, len) (always completes in full; returns len); `1` putchar(`a0`) (gcpu
  compatible, `a0` unchanged); `63` read (EOF); `214` brk; anything else returns `-ENOSYS`.
* CSRs: `cycle`, `time`, `instret` (+`h`, and `mcycle`/`minstret`) all return the retired-instruction
  count, so runs are deterministic; `mhartid` = hart index; `mscratch` is read/write. Other CSRs,
  or writes to read-only ones, are illegal instructions.
* `ebreak` stops the hart (status `break`); illegal instructions and access faults stop it with
  status `fault`, RISC-V `mcause` numbering in `cause`, and `tval`. There is no trap delegation.
* Retired-instruction count: every completed instruction counts, including the exiting `ecall`;
  faulting instructions and `ebreak` do not. `--budget B` stops a hart after exactly `B`.
* stdout: per-hart ring in mapped (pinned) host memory. The GPU writes the bytes itself (packed
  into 32-bit stores, ring words interleaved across harts so lockstep printing coalesces); the
  host copies them out between launch slices. There is no CPU work per instruction or per
  syscall. A hart whose ring is full parks on its `write` until the next slice.
* Code: fetched from a pre-decoded image of the ELF's executable segment. Stores into code are
  not seen until the hart executes `FENCE.I`; from then on that hart decodes every instruction
  from its own RAM (self-modifying code works, more slowly). Code outside the executable segment
  is also decoded from RAM.

## Tiers and design

**Pre-decoding.** Every instruction is decoded once into an 8-byte micro-op (`op, rd, rs1, rs2,
imm`) with branch/jump targets and `auipc` results made absolute and writes to `x0` redirected to
a sink register (no per-instruction `x0` fix-up). All tiers except `ref` use it.

| Tier | What it is |
|---|---|
| `ref` | Independent reference interpreter, raw-bit decode each step, unlimited output. Used to check the others. |
| `cpu` | Pre-decoded interpreter, one hart per CPU thread (`--threads`, default all 96). |
| `gpu` | Interpreter kernel, one hart per CUDA thread; registers in shared memory (`[reg][thread]`, bank-conflict free for any register index). `--mode 0`: each thread fetches and dispatches its own instruction. `--mode 1`: per warp, the lanes whose (program, pc) is the warp minimum run one whole basic block together (`__reduce_min_sync`), so fetch and dispatch are warp-uniform and lanes that drifted apart re-converge. |
| `jit` | Whole-program translation to CUDA C, compiled with NVRTC (parallel, cached on disk by source hash). Basic blocks become labels, guest registers become C locals (GPU registers), direct branches become `goto`s, indirect jumps go through a `switch` over block leaders. ALU/M ops and aligned in-RAM loads/stores are inline; everything else (ecall, CSR, AMO, FENCE.I, misaligned/MMIO/faulting accesses, jumps to non-leaders) drops into the shared interpreter until the next leader. Leaders come from a reachability pass (entry, branch targets, return points, code addresses found in data). The budget is a 32-bit countdown checked once per block; a block that would cross it is interpreted, so stops are exact. `--jit-mode 0`: blocks chain directly (hardware handles divergence). `1`: every block ends in the min-pc warp scheduler. `2` (default for >64 harts): hybrid, chaining directly while the whole live warp is on the same path and the branch is uniform, otherwise re-converging through the scheduler. |

**Memory layout** (`--layout`): `0` = each hart's RAM contiguous; `1` = word-interleaved across
harts (word `w` of hart `h` at `w * n + h`), so harts executing the same code touch adjacent
words and loads/stores coalesce.

All GPU tiers keep hart state as structure-of-arrays in device memory, run in launch slices
(`--slice`, default 4M instructions per hart), and can switch between tiers at slice boundaries
because they share the state layout.

## Results (A100-SXM4-80GB, GPU 6; EPYC 74F3, 96 hardware threads; 2026-12-04)

All numbers are retired guest instructions per second from `bench/run_bench.py`
(`logs/vm/bench.json`, `logs/vm/bench.log`; tables generated by `bench/report.py`). GPU times
cover the kernel launches and the host draining stdout between slices; they exclude RAM
initialisation and JIT compilation, which are listed separately. Every run's per-hart stdout and
exit code were compared with the natively compiled program (see Correctness). Single runs, not
best-of: repeated runs varied by up to about 25% for some configurations (e.g. qsort with direct
chaining: 78-101 G on different runs), more on the shared CPU.

Benchmarks (`guests/`, C compiled with clang -O2 for rv32im): `loop` = the 7-instruction hash
loop used in REPORT.md (assembly, 7M instructions, no memory traffic, no divergence); `sieve`
(byte-array sieve, n = 30,000..59,999 per hart); `qsort` (recursive quicksort of 1,500..2,999
random words, half the harts with many duplicates); `crc32` (table built at run time, 8 random
buffers of 2..8 KiB); `collatz` (256 trajectories with 64-bit arithmetic, start depends on the
hart); `strhash` (random words into an open-addressing FNV-1a table with string compares, then
1,200 lookups); `matmul` (two 32x32 integer matrix products). Each hart gets different data
(seeded by the hart index), so control flow and memory addresses diverge.

### Baselines (from REPORT.md, re-measured here where noted)

| Executor | 1 hart | many harts |
|---|---:|---:|
| gcpu `cuda-supervisor` (one hart only) | 0.69 M (REPORT); 0.42-0.43 M end-to-end in our cross-check (7M-instruction loop in 16.1-16.5 s, start-up included) | - |
| minimal CUDA interpreter `bench/vm/rv32_gpu_idx` | 6.0 M | 155.8 G at 27,648 harts; re-measured: 244 G at 110,592, 288 G at 221,184 |
| minimal C interpreter `bench/vm/rv32_min`, 1 core | 415 M (REPORT); 332 M re-measured today | - |

### Headline

| | rvvm | vs gcpu (0.69 M) | vs minimal CUDA interp. | vs C interp. |
|---|---:|---:|---:|---:|
| `loop`, 1 hart, JIT | **195.6 M** | 283x | 32.6x (6.0 M) | 0.59x (332 M today) |
| `loop`, 65,536 harts, JIT (direct) | **7.65 T** | | 49.1x its 155.8 G; 26.6x its 288 G at 221k harts | |
| `loop`, 262,144 harts, JIT (direct) | **8.16 T** | | 28x its 288 G | |
| divergent benchmarks, 65,536 harts, JIT default (hybrid) | **30 G - 0.62 T** | | | CPU tier on all 96 threads: 11.5 - 18.6 G |
| divergent benchmarks, 1 hart, JIT | **64 - 136 M** | 92.9x - 197x | 10.7x - 22.7x | CPU tier, 1 core: 160 - 274 M |

So: with its default settings the GPU JIT runs these divergent sandboxes at 2.1-38.8x the whole
96-thread CPU (65,536 harts; 5.4x on qsort with its best mode); a single GPU hart is 1.2-3.6x
slower than one CPU core running the CPU tier. The full-ISA GPU interpreter reaches 0.20-0.24 T on
the loop, slightly below the minimal 7-opcode interpreter (288 G); the JIT is what makes the
difference, and the interpreter's main job is the JIT's fallback.

### Single hart

| program | instr/hart | CPU interp, 1 core | GPU interp, 1 hart | GPU JIT, 1 hart | native x86, 1 core (guest-instr equiv.) | JIT compile |
|---|---:|---:|---:|---:|---:|---:|
| loop | 7,000,008 | 284.8 M | 3.7 M | 195.6 M | - | 0.31 s |
| sieve | 6,535,310 | 246.1 M | 3.5 M | 81.1 M | 3.6 G | 0.64 s |
| qsort | 3,472,066 | 175.6 M | 3.4 M | 71.3 M | 3.6 G | 1.00 s |
| crc32 | 6,741,333 | 244.9 M | 3.3 M | 126.7 M | 5.3 G | 0.77 s |
| collatz | 2,903,149 | 160.4 M | 3.6 M | 136.2 M | 5.2 G | 0.76 s |
| strhash | 5,442,281 | 229.3 M | 3.3 M | 64.1 M | 3.8 G | 1.06 s |
| matmul | 10,321,863 | 274.4 M | 3.2 M | 84.1 M | 6.7 G | 0.60 s |

GPU interpreter: one thread per hart, `--mode 0`; JIT: `--jit-mode 0 --layout 0`; each run repeats the work 20x (`--reps`), loop excepted. The native column is the same C code compiled for x86 (`gcc -O2`), expressed in guest instructions per second.

### Many harts: hart-count sweep (128 KiB RAM per hart)

**GPU JIT, hybrid (jit-mode 2, interleaved RAM)** (aggregate guest instr/s, run to completion)

| program | 32 harts | 1,024 harts | 4,096 harts | 16,384 harts | 65,536 harts | 262,144 harts |
|---|---:|---:|---:|---:|---:|---:|
| loop | 2.6 G | 83.7 G | 0.33 T | 1.28 T | 4.70 T | 5.45 T |
| sieve | 422.6 M | 13.0 G | 51.2 G | 0.19 T | 0.59 T | 0.69 T |
| qsort | 27.5 M | 838.2 M | 2.8 G | 9.4 G | 30.4 G | 31.8 G |
| crc32 | 884.8 M | 20.7 G | 87.8 G | 0.23 T | 0.43 T | 0.34 T |
| collatz | 260.5 M | 10.0 G | 39.0 G | 0.14 T | 0.42 T | 0.57 T |
| strhash | 33.6 M | 1.2 G | 4.5 G | 16.9 G | 55.2 G | 68.0 G |
| matmul | 1.4 G | 26.5 G | 93.2 G | 0.20 T | 0.62 T | 0.77 T |

**GPU JIT, direct chaining (jit-mode 0, contiguous RAM)** (aggregate guest instr/s, run to completion)

| program | 1 harts | 32 harts | 1,024 harts | 4,096 harts | 16,384 harts | 65,536 harts | 262,144 harts |
|---|---:|---:|---:|---:|---:|---:|---:|
| loop | 195.8 M | 6.3 G | 0.20 T | 0.80 T | 2.86 T | 7.65 T | 8.16 T |
| sieve | 84.8 M | 99.2 M | 3.0 G | 12.0 G | 44.9 G | 0.13 T | 0.15 T |
| qsort | 71.7 M | 84.3 M | 2.4 G | 9.4 G | 33.8 G | 78.1 G | 99.1 G |
| crc32 | 122.6 M | 116.5 M | 3.4 G | 13.6 G | 51.8 G | 0.15 T | 0.19 T |
| collatz | 127.1 M | 114.6 M | 4.0 G | 16.0 G | 46.7 G | 0.16 T | 0.20 T |
| strhash | 72.7 M | 77.1 M | 2.4 G | 9.4 G | 32.4 G | 83.8 G | 0.10 T |
| matmul | 82.8 M | 1.2 G | 28.7 G | 84.3 G | 89.1 G | 93.4 G | 78.8 G |

**GPU interpreter, min-pc blocks (mode 1, interleaved RAM)** (aggregate guest instr/s, run to completion)

| program | 32 harts | 1,024 harts | 4,096 harts | 16,384 harts | 65,536 harts | 262,144 harts |
|---|---:|---:|---:|---:|---:|---:|
| loop | 129.2 M | 4.1 G | 16.5 G | 61.6 G | 0.20 T | 0.24 T |
| sieve | 85.5 M | 2.7 G | 10.9 G | 40.7 G | 0.12 T | 0.15 T |
| qsort | 8.4 M | 242.1 M | 908.0 M | 3.3 G | 10.7 G | 13.9 G |
| crc32 | 79.4 M | 2.3 G | 9.2 G | 34.0 G | 0.10 T | 0.12 T |
| collatz | 62.0 M | 1.8 G | 7.1 G | 25.9 G | 80.5 G | 0.10 T |
| strhash | 9.9 M | 301.1 M | 1.2 G | 4.5 G | 14.3 G | 18.1 G |
| matmul | 106.8 M | 2.8 G | 11.0 G | 40.0 G | 0.14 T | 0.18 T |

**CPU interpreter, 96 threads** (aggregate guest instr/s, run to completion)

| program | 4,096 harts | 65,536 harts |
|---|---:|---:|
| loop | 18.6 G | 18.1 G |
| sieve | 15.4 G | 15.2 G |
| qsort | 13.8 G | 14.4 G |
| crc32 | 16.8 G | 14.7 G |
| collatz | 7.1 G | 14.2 G |
| strhash | 15.3 G | 11.5 G |
| matmul | 17.1 G | 18.6 G |

### Divergence handling and memory layout (65,536 harts, run to completion; best per row in bold)

| program (65,536 harts) | int m0 L0 | int m0 L1 | int m1 L0 | int m1 L1 | jit m0 L0 | jit m0 L1 | jit m1 L0 | jit m1 L1 | jit m2 L0 | jit m2 L1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| loop | 0.18 T | 0.17 T | 0.22 T | 0.19 T | **7.63 T** | 7.63 T | 2.30 T | 2.32 T | 4.69 T | 4.70 T |
| sieve | 45.7 G | 34.5 G | 92.1 G | 0.13 T | 0.13 T | 72.5 G | 0.14 T | 0.35 T | 0.15 T | **0.59 T** |
| qsort | 33.4 G | 26.9 G | 12.8 G | 10.8 G | **77.6 G** | 31.7 G | 47.9 G | 31.7 G | 40.6 G | 30.1 G |
| crc32 | 28.0 G | 25.5 G | 98.3 G | 0.10 T | 0.15 T | 47.6 G | 0.33 T | 0.42 T | 0.32 T | **0.43 T** |
| collatz | 36.5 G | 35.4 G | 87.6 G | 80.8 G | 0.16 T | 0.16 T | 0.27 T | 0.24 T | 0.40 T | **0.43 T** |
| strhash | 25.6 G | 27.6 G | 15.5 G | 14.3 G | **83.8 G** | 65.4 G | 77.8 G | 76.7 G | 50.1 G | 55.2 G |
| matmul | 70.9 G | 0.13 T | 71.9 G | 0.14 T | 93.1 G | **0.66 T** | 92.7 G | 0.53 T | 92.9 G | 0.62 T |

### Steady state vs run to completion

With a budget, every hart retires exactly 140,000 instructions, so no hart finishes early (no tail):

| program (65,536 harts, budget 140,000 each) | GPU interp (mode 1) | GPU JIT (mode 2) | CPU, 96 threads |
|---|---:|---:|---:|
| loop | 0.19 T | 4.23 T | 19.8 G |
| sieve | 0.12 T | 0.63 T | 18.6 G |
| qsort | 14.4 G | 38.4 G | 16.4 G |
| crc32 | 99.5 G | 0.53 T | 17.2 G |
| collatz | 0.11 T | 0.66 T | 13.7 G |
| strhash | 15.7 G | 61.5 G | 17.3 G |
| matmul | 0.15 T | 0.83 T | 18.0 G |

### Mixed batch: all 7 programs in one batch of 65,536 harts

The JIT runs one kernel per program (concurrently, on separate streams). With round-robin
assignment each kernel has only one lane in seven active per warp, which removes most
intra-warp divergence and spreads the work over all warps, so it is faster than grouping.

| all 7 programs, 65,536 harts | interp mode 0 | interp mode 1 | JIT mode 0 | JIT mode 2 | CPU, 96 threads |
|---|---:|---:|---:|---:|---:|
| round-robin (7 programs in every warp) | 23.6 G | 20.6 G | 0.38 T | 0.20 T | 15.2 G |
| grouped (contiguous blocks) | 32.8 G | 40.4 G | 0.22 T | 0.16 T | 15.4 G |

### What made the difference (measured during development, 65,536 harts unless noted)

| Change | Effect |
|---|---|
| JIT instead of interpreter: guest registers in GPU registers, no fetch/dispatch, blocks chained by `goto` | `loop` 0.20 T -> 7.65 T; single hart 3.7 M -> 196 M |
| Min-pc warp scheduling of whole basic blocks (interpreter mode 1, JIT modes 1/2) | lanes that drift apart re-converge: e.g. JIT `sieve` 0.13 T (direct) -> 0.59 T (hybrid), interpreter `crc32` 28 G (mode 0) -> 0.10 T (mode 1). It hurts on data-dependent code (`qsort`, `strhash`), where free-running lanes overlap better |
| Word-interleaved hart RAM | coalesces lockstep accesses: JIT `matmul` 93 G (contiguous) -> 0.62-0.66 T, hybrid `sieve` 0.15 T -> 0.59 T; but per-hart sequential scans lose locality, so data-dependent code prefers contiguous RAM (`qsort` with direct chaining: 31.7 G interleaved vs 77.6 G contiguous) |
| stdout path: head/tail in device memory, bytes packed into 32-bit stores, ring words interleaved across harts, no system fence (host drains after the launch completes) | `matmul` 96-320 G -> 556-624 G, `sieve` 106-344 G -> 595-602 G (the end-of-run printing had dominated; with output disabled the same runs reach 790 / 680 G) |
| Budget as a 32-bit countdown checked once per block (was a 64-bit compare and add) | `loop` 4.8 T -> 7.6 T; single hart 158 M -> 188 M |
| JIT leaders from a reachability pass (was: every word of the executable segment) | a fuzz program with code and data in one segment: 7,993 -> 26 translated blocks |
| One JIT kernel per program, launched on separate streams so they run concurrently (was: one after another) | mixed batch of 7 programs, 65,536 harts, direct chaining: grouped 86 G -> 220 G, round-robin 0.24 T -> 0.38 T |
| Cache misses compiled in forked child processes (NVRTC serialises compiles inside one process) | 61 riscv-test programs: 4.3 s instead of roughly 1 s per program |

Tried and removed because they did not pay off (details in `logs/vm/rejected_ideas.txt`):
re-sorting harts into warps by pc between launches (harts re-diverge within a few hundred
instructions and every extra launch adds a barrier: qsort 27.9 G -> 19-20 G); adaptive choice
between direct chaining and the hybrid by timing short probe launches (the start of a program
is uniform and favours direct chaining, divergence comes later: crc32 43 G adaptive vs 121 G
hybrid-only); occupancy hints via `__launch_bounds__` (no consistent gain).


## Correctness checks (all run on the final build)

| Check | What is compared | Outcome |
|---|---|---|
| Official riscv-tests, rv32ui + rv32um + rv32ua (61 tests, incl. `fence_i` self-modifying code, `ma_data` misaligned accesses, `lrsc`) | `tests/run_riscv_tests.py`: one multi-program batch per tier (61 programs x 3 harts), on 7 tier configurations (ref, cpu, interp mode 0/layout 0, interp mode 1/layout 1, JIT modes 0/1/2) | **61/61 pass on all 7 configurations**; final registers, pc, retired count and stdout of all 183 harts identical across tiers (one digest), retired counts identical |
| Differential fuzzing | `tests/fuzz.py`: random RV32IMA+Zicsr programs (ALU/M, aligned + misaligned loads/stores, AMOs, LR/SC, CSRs, calls through `jalr`, write/putchar/UART output, faults, illegal instructions, `ebreak`, FENCE.I + self-modifying stores, a backward loop, and a final checksum of the data region written to stdout). 100 programs x 4 harts per round, each round run to a 1M-instruction budget and to a random small budget (checks exact stops), with a 256-byte ring and 3001-instruction slices (exercises blocking output and resuming), on the same 7 tier configurations. Per hart: status, exit code, pc, cause/tval, retired count, all 32 registers, stdout | **24 batch comparisons (12 rounds x 2 budgets, seeds 11 and 7: 1,200 programs, 4,800 harts each run twice), 0 mismatches** (103,605,959 reference instructions); after the last change (concurrent JIT streams) 4 rounds were re-run: 8 comparisons, 0 mismatches |
| Cross-check with gcpu's own machine | `tests/xcheck_gcpu.py`: same binaries, same entry registers; exit code, stdout bytes and retired-instruction count. The 61 riscv-tests and gcpu's `hello`/`mmio_uart` examples on gcpu's `python` executor; the original counted loop (`bench/vm/loop_1000000.s`, gcpu's assembler) and the 6 C benchmarks x 3 harts (+ loop) on gcpu's `cuda-supervisor` | **83/84 identical.** The only difference: `rv32ua-lrsc`, where gcpu fails the official test (case 2: a `sc.w` without a reservation must fail; gcpu's `SC_W` always stores and returns 0). rvvm passes it. |
| Benchmarks vs native code | `bench/run_bench.py`: every hart's stdout and exit code from every benchmark run compared with the same C source compiled natively for x86 (`guests/build/*.host`) | **13,719,228 hart results from 279 runs, 0 mismatches** |
| Python wrapper | `tests/test_python.py`: 3 programs, 300 harts with different inputs, 64-byte rings; CPU, GPU-interpreter and JIT results identical and equal to native | pass |

Bugs found by these checks during development and fixed: `write()` being short when the ring
was nearly full (guests that ignore the return value lost output), and the JIT re-entering
translated code after `FENCE.I` when a launch slice ended (fuzzer, seed 11, program `f1_27`).

## Linux mode and CPython (feasibility spike, 2026-12-09)

Real CPython 3.12.16 (with its stdlib, `python3 -m unittest`) runs unmodified on every tier.

**Guest build** (all under `/opt/gcpu-data/pyrv/`, ~600 MB): musl 1.2.5 built for
`riscv32` with zig 0.13's clang (zig's own riscv32-linux-musl CRT/compiler_rt is broken, so
`scripts/rvmusl-cc` compiles as `riscv32-linux-musl` and links as freestanding against our
`sysroot/`), then CPython cross-built with `--host=riscv32-unknown-linux-musl`, a native 3.12 as
build python, `MODULE_BUILDTYPE=static`, no dlopen (`scripts/config.site-rv32`). Result:
`build/rv32/python`, one static rv32ima/ilp32 soft-float ELF (4.1 MB text = 1.03 M instructions,
84 built-in extension modules incl. sqlite3; no zlib/ssl/ctypes/lzma/bz2/readline). Guest `/usr` =
`fsroot/usr` (stdlib + .pyc, 20 MB, tests/idlelib/tkinter dropped).

**Linux mode** (`src/linux.h`, `src/lx_sbx.h`, `src/fs.cpp`): enabled by `--mount`/`--env`/`--` on the command
line (`Batch::kernel_size`, `setup_linux`, `build_fs`). Same code on CPU, GPU interpreter, JIT fallback and GCPU's
pyvm (called from `syscall()` in exec.h when the hart has a kernel area). The initial stack (argc/argv/envp/auxv)
is the hart's input block. File system: a read-only RVFS image built from host directories (one copy per batch,
shared by all harts) plus a per-hart writable overlay (256 entries, contents in guest pages; create / write /
truncate / rename / unlink / mkdir / rmdir, copy-up, whiteouts). Optionally (`HartIO::ws`) `/workspace` and `/tmp`
are an agent's VRAM workspace in sbx_vfs layout (read in place; writes go to the overlay and agentd commits them).
Per-hart kernel state (fd table, cwd, page bitmaps, overlay, ENOSYS counters) is a 128 KiB **kernel area outside
guest RAM** (`h.kmem`; the guest cannot address it), zero at start, initialised on the first syscall. Per-hart I/O
(`lx::HartIO`): stdin bytes, separate stdout/stderr buffers (or the ring), a zygote request. Time = 10 ns per retired
instruction, getrandom = per-hart xorshift: all tiers give bit-identical results (same digests).

**Zygote snapshots** (`--snapshot`, `--from-snapshot`): `guests/python/_gcpu_zygote.py` starts CPython, imports
unittest and ~80 common modules, `gc.freeze()`s and parks on `read("/dev/gcpu-request")`; `rvvm run --snapshot
python.snap` writes the parked hart (pre-decoded code, 18 MiB of non-zero RAM pages, kernel area, the /usr image).
`--from-snapshot python.snap --ws DIR --cwd /workspace -- python3 ARGS` forks harts from it: the request carries
cwd, argv and environment, and the zygote then does what CPython's main does (-c, -m, a script, stdin, flags,
sys.path[0], shadowed preloaded modules dropped, tracebacks without its own frames, exit status). Per call that
leaves 0.8 M instructions for `python3 -c "print(1+1)"` (was 41 M) and 7.9 M for the 01_stats_median unittest run
(was 202 M; 13 M before the zygote pre-compiled unittest/argparse's regular expressions and cached unittest's argument
parsers; median over the 74 benchmark repos 25 M, was 30 M). `tests/py_diff.py` runs every bench/agentic repo's visible test command this way on the CPU tier and
against a native CPython 3.12: 68 / 74 identical (stdout, stderr, exit status); of the 6 differences, 3 are only
random temp-file names or timing in warnings, 1 is ctypes (fails on both), 2 start subprocesses (ENOSYS).
CPython is built with sqlite3 (SQLite 3.55 amalgamation); `guests/python/build.sh` has every build step.

**GCPU pyvm** (`src/pyvm_abi.h`, `src/pyvm_kern.h`; agentd side in `sandbox/csrc/pyvm.{h,cu}`): a persistent
kernel with one block per job slot forks the snapshot per call (64 MiB copy, ~18 ms) and runs it with the
interpreter or a JIT translation: `rvvm jitc python.snap --pyvm --jit-profile calls.prof --jit-cover C --cubin-out
pyvm.cubin` emits `pv_run()` for the hot blocks of a per-call profile (`tests/py_diff.py --profile`) and compiles it
ahead of time (cached by source hash; the binary never changes, so this is a one-time cost per build). The cubin
targets the GPU it is built on (`--arch sm_XX` to choose): a cubin loads only on its own GPU generation, so
an sm_80 `pyvm.cubin` does not load on Hopper or Blackwell, and agentd then falls back to the interpreter.

| pyvm kernel (A100, agentd, `sandbox/tests/agentd_py.py`) | compile | M instr/s | unittest call (13 M instr) |
|---|---:|---:|---:|
| interpreter (exec.h) | - | 1.7 | 8.0 s |
| JIT, 10 k hot instructions (70% of the profile) | 206 s | 1.5 | 8.9 s |
| JIT, 21 k hot instructions (85%) | 1,150 s | 5.7 | 2.2 s |
| JIT, 28 k hot instructions (90%) | 2,828 s | 6.0 | 1.25 s (7.9 M instr, current zygote) |
| interpreter with gpu_rt.h's fast_exec + 4-uop fetch (coordinator, 12-10) | - | 3.8 | 3.5 s (13 M) |
| JIT 90% with fast_exec in its fallback | 2,581 s | 2.4 | (reverted: 96 regs vs 72) |

Below ~80% coverage the translated code loses to the interpreter (every exit to the fallback interpreter copies
the 31 registers out and back); NVVM's compile time grows super-linearly with one giant function (99% = 55 k
instructions did not finish in 42 min). A specialised inline interpreter switch with registers in shared memory was
slower (1.0 M/s) than exec.h's.

```sh
P=/opt/gcpu-data/pyrv
build/rvvm run --tier cpu --ram 32M --stack 2M --print --mount /usr=$P/fsroot/usr \
    --mount /workspace=$P/work/stats_repo --cwd /workspace $P/build/rv32/python -- \
    /usr/bin/python3 -m unittest discover -s tests            # RVVM_STRACE=1: syscall trace (CPU tier)
bench/cpython_bench.sh cpu | gpu --mode 0 | jit --jit-profile $P/prof/ut.prof --jit-cover 0.9
build/rvvm run --tier cpu ... --profile-out F ...               # per-instruction profile (1 hart)
build/rvvm jitc prog.elf --jit-profile F --jit-cover C [--arch sm_XX] [-o src.cu]   # offline NVRTC timing, fills the cache
```

Syscalls: read write readv writev pread64 pwrite64 openat close llseek statx getdents64 faccessat(2)
readlinkat getcwd chdir fchdir mkdirat unlinkat renameat(2) ftruncate64 dup dup3 fcntl64 (incl. record locks:
no-ops) ioctl(ENOTTY)
brk mmap2 (anonymous + private file copies, MAP_FIXED) munmap mremap(ENOMEM) mprotect madvise msync
clock_gettime64 clock_getres64 clock_nanosleep64 getrandom uname set_tid_address set_robust_list
rt_sigaction rt_sigprocmask sigaltstack get{pid,ppid,tid,uid,euid,gid,egid,pgid} setpgid setsid
umask sched_getaffinity sched_yield prlimit64 getrusage sysinfo ppoll futex kill/tkill/tgkill
(terminate) wait4(ECHILD) socket(EAFNOSUPPORT) fsync/fdatasync/sync/fchmod(at)/fchownat/utimensat
(no-ops) exit exit_group. Everything else: ENOSYS (counted). Observed ENOSYS: pipe2 and clone
(subprocess, threading.Thread start -> clean Python exceptions).

**Measurements** (A100 GPU 2, EPYC CPU shared with other jobs; seconds exclude RVFS build 0.12 s, GPU
init 0.3 s and JIT compile; all tiers produce identical digests). Native = host python3.12 (same
version, x86-64, `-B`, pycs present), mean of 10.

| 1 hart | guest instr | native 3.12 | CPU tier (1 core) | GPU interp (mode 0) | GPU JIT (hot 90%) |
|---|---:|---:|---:|---:|---:|
| `python3 -c "print(1+1)"` | 41.0 M | 0.015 s | 0.41 s (100 M/s) | 19.9 s (2.06 M/s) | 5.0 s (8.2 M/s) |
| `python3 -m unittest discover -s tests` (01_stats_median, 3 tests) | 202.5 M | 0.042 s | 1.3-1.5 s (133-153 M/s) | 99.2 s (2.04 M/s) | 24.9 s (8.1 M/s) |

JIT with a CPU-tier profile (`--jit-profile`, unittest run; 166 k distinct pcs executed, 90% of
instructions in 13.9 k pcs, 99% in 49.5 k, 99.9% in 90 k of the 1.03 M):

| translated instr (coverage) | NVRTC compile | cubin | regs / local | unittest, 1 hart |
|---:|---:|---:|---|---:|
| 993 (42.7%) | 13.6 s | 1.07 MB | 96 / 2.8 KB | 62.1 s |
| 2,993 (62.9%) | 31.8 s | 1.36 MB | 96 / 2.8 KB | 48.7 s |
| 5,989 (74.9%) | 101.5 s (ptxas -O0/-O1: 98 s) | 1.93 MB | 96 / 2.9 KB | 37.7 s |
| 16,839 (90.0%) | 702.5 s | 4.55 MB | 96 / 2.9 KB | 24.9 s |
| 55,071 (99.0%) | > 42 min (stopped) | | | |

Compile time grows super-linearly and is spent in NVVM, not ptxas; the whole binary (1.03 M
instructions, ~110 MB of CUDA C) is out of reach for one-kernel translation. Even fully
translated, a single hart would run at only ~12 M instr/s (extrapolated): CPython is
load/pointer-chasing heavy and every guest access is a dependent global-memory access.

Many harts (32 MiB RAM each, same command): CPU tier 96 harts 3.3 s (29 runs/s, 5.9 G instr/s);
GPU interpreter mode 1, 256 harts: 77 s with identical hash seeds (`--env PYTHONHASHSEED=0`, lanes
stay converged; 674 M/s, 3.3 runs/s), 202 s with per-hart seeds (256 M/s); JIT hybrid (6 k hot
instructions, 284 s compile) 256 harts: 51 s converged (1.01 G/s), 309 s with per-hart seeds.

## Known limits

* No compressed (C), F/D, or privileged ISA (no traps, interrupts, MMU, `mret`). gcpu's musl ELFs
  are built for RV32GC with hard-float, so they do not run; the block device at `0x10001000` is
  not emulated. Faults stop the hart rather than trapping into guest code.
* One GPU thread is a slow computer: the JIT runs a single hart at 64-196 M instr/s, below the
  CPU interpreter on one core (160-285 M). Single-hart work belongs on the CPU.
* JIT compile time is 0.3-2 s per program (NVRTC). Batches with many programs compile them in
  forked child processes, because NVRTC serialises compiles inside one process (61 programs:
  4.3 s with 48 processes). Cubins are cached on disk by source hash (`build/jitcache`, or `$RVVM_JIT_CACHE`). Code that is only reached by
  indirect jumps to addresses not found statically runs on the fallback interpreter.
* Which divergence strategy wins depends on the program (see the ablation): data-dependent code
  (qsort, strhash) prefers direct chaining with contiguous RAM; loops with varying trip counts
  (sieve, crc32, collatz) prefer the hybrid scheduler with interleaved RAM. There is no automatic
  choice (a probing approach was tried and rejected, `logs/vm/rejected_ideas.txt`).
* Run-to-completion throughput includes a tail: harts with less work finish early and leave the
  GPU partly idle (compare the steady-state table).
* All hart RAM is allocated up front (`harts x ram`, 32 GiB for 262,144 x 128 KiB); RAM
  initialisation (about 0.5 s for 8 GiB) and JIT compilation are reported separately and are not
  included in the instr/s figures.
* stdout is drained between launch slices only; a hart that fills its ring waits for the end of
  the slice. Stores into the code region are seen only after `FENCE.I` (as RISC-V allows).
* A batch with several programs launches one JIT kernel per program over all threads (lanes of
  other programs idle), concurrently on separate streams.
* The many-hart CPU figures were measured on a shared machine (load average about 9 of 96
  hardware threads from other users).

