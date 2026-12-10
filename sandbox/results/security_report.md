# GCPU security hardening: fuzzing the GPU userland, seccomp allow-list, deployment guide (2026-12-09)

Scope: roadmap step 5 without engine work. Threat model: **protect the host from the agents**. The model, its
tool calls and tool outputs are untrusted.

Constraints followed:
- Only GPU 4 was used.
- `agentd.cu`, `libsbx_agentd.so`, `core/` and `agentd_host.py` were not touched. Nothing was committed.
- Shared files were replaced atomically (temp file + `mv`) after the coordinator's note. `jail.py` was checked importable and working after every change.

## 1. Summary

**Bugs.** 36 entries, all in the GPU userland headers (`sbx_*.h`), all fixed with local changes (212 added or changed lines across 6 headers; `results/security_headers.patch`):

| Class | Entries | Worst consequence |
|---|---|---|
| Out-of-bounds writes/reads | 14 | Arena overflow corrupting neighbouring memory; on the GPU, a host/device divergence |
| GPU stack overflows | 6 | Kills the shared CUDA context: the engine and every agent on the GPU. A natural `mkdir -p a/…/a && tree` did it. |
| Unbounded or super-linear time | 11 | `Select-Object -Unique` 190 s, `printf %999999999s` 84 s, `grep -o` > 300 s on one GPU thread |
| `/skills` and path integrity | 2 | Sealed `/skills` modified; a marker byte inside a workspace path |
| Policy bypass of the GPU URL check | 1 | `https://evil#.github.com` sent to the host |
| UB and silent wrong answers | 2 groups | About 13 UB sites; `seq 1 1000000 \| wc -l` answered 615058 |

Each is in the table in §3, with a minimal repro, its impact and the fix's location.

**Exactness suites are unchanged after all fixes** (§5):

| Suite | Result |
|---|---|
| sh_diff with traces | 501 pass, plus the same 3 environment-only failures as before |
| sh_diff unit | 180/180 |
| ps_test | 32/32 |
| tok_diff | 220,157/220,157 |
| agent_parity | 1070/1070 |
| sh_gpu_test | 1089/1089 GPU == host |
| tok_gpu_test | 70,157/70,157 |
| tools_replay | 19/20 reads (the known harness artifact), 161/161 writes, 10/10 edits |

**Seccomp allow-list.** It is now the default; the denylist is kept as `Jail(seccomp="deny")`.
- Red team: 72 attacks, **0 escapes**, every outcome identical to the denylist.
- Benign compatibility: 543/545 recorded JAIL commands identical; the other 2 differ only by a random `uuid4()`.
- The synthetic build/test workload (7 scripts) and 5 NET-mode calls behave the same under both profiles.
- §4 has the details.

**Jail host CPU.** Per call: 0.202 s → 0.052 s. `_uid_tasks` now uses a stat-filtered `/proc` scan plus a 1 s cache, and is thread-safe. The red-team rerun still gives 0 escapes and the fork bomb is contained (§4).

**The 3 sh_diff trace failures are not a regression.** They are present in my 00:37 baseline, before any edit, and are identical with the old library and either seccomp profile. Causes: `rg` is missing in the reference jail, and `sleep 25` exceeds the harness's 20 s limit (§5).

**Deployment guide:** `docs/SECURITY_DEPLOYMENT.md`.

**Needs the other engineer: every header fix only reaches production when agentd is rebuilt** (§7).

## 2. What I built

All tooling is in a scratch directory (the fuzzer sources are not part of this release) unless a path says otherwise.

**Host fuzzer (`fuzz_host.cpp`).** Coverage-guided and mutational, in C++. There is no clang/libFuzzer here, so it is built as follows:
- Built with g++ `-O1 -g -fsanitize=address,undefined -fsanitize-coverage=trace-pc`.
- An AFL-style edge map is filled from `__sanitizer_cov_trace_pc` (in `cov.cpp`).

*Arena instrumentation.* The userland allocates from one big arena per agent, so plain ASan cannot see overflows *inside* it.
- `mkpatch.py` copies the headers into `asan_src/` and rewrites `sbx_alloc()`.
- Every block gets a 16-byte poisoned redzone, and the arena is poisoned on reset.
- The arena size varies per input (8 MiB, 1 MiB, 64 KiB or 16 KiB) so that the out-of-memory paths run too.
- The originals stay untouched; this is how most memory bugs became visible.

*World.* One `SbxAgent` holds sh_diff's fixture, a private `/tmp`, two skills under a **sealed** `/skills`, and a binary/invalid-UTF-8 file. It is restored from a snapshot before every input.

*Modes:*

| Mode | Input |
|---|---|
| `S` | bash subset |
| `P` | PowerShell |
| `A` | A whole agent turn. Text is tokenized; `<tool_call>` and similar strings become the special ids. Policy profiles vary per input. The jail answers with hostile output (spelled-out specials, invalid UTF-8, 70 KB). |
| `K` | Tokenizer |
| `R` | Regex, all dialects, iterating every match |
| `G` | `glob_any` / `fnmatch` / `globmatch` |
| `N` | `sbx_path_norm` |

*Properties checked after every execution:*
- No live VFS path with an empty, `.` or `..` component.
- A reserved byte only as the `/tmp` or `/skills` prefix.
- Every inode can be found through the hash table.
- `/skills` unchanged: path, flags, mode, size, mtime and content digest.
- Rollback after UNSUPPORTED restores the workspace digest exactly.
- `path_norm` never leaves its namespace and never writes past `SBX_PATH_MAX`.
- Tokenizer: no id ≥ 248044 (special or added) from text, and `decode(encode(x)) == sanitize(x)`.
- RESUME has exactly `2·ncalls + 2 (+1)` special ids.
- The gpu-only profile never escalates, the offline profile never escalates a NET call, and DEVICE/HOSTFS calls never escalate.
- Time: inputs slower than 250 ms are saved; a 10 s alarm records a hang.

*Mutations:*
- byte flips and random bytes, inserts, deletes, duplication, truncation;
- dictionary tokens: shell/PowerShell metacharacters, heredocs, traversal paths (`../`, `//`, `/skills/..`, `/tmp/../`, `~`, `$HOME`), regex/glob syntax, tool-call XML tags, special-token strings, invalid UTF-8, extreme numbers;
- splicing;
- **deep nesting** of `(` `{` quotes `$(` `[` `\(` `!` `xargs`, up to 3000 levels;
- huge repeats (up to 400 KB);
- many calls per turn.

*Seeds* (`mkseeds.py`, 8,325 inputs):
- all bash and PowerShell commands, grep patterns, globs, paths and tool outputs from `sessions.placed.jsonl`;
- the sh_diff and ps_test cases;
- 1,500 recorded turns rendered in the Qwen3-Coder tool-call format;
- hand-written adversarial cases.

*Drivers:*
- `campaign.sh` runs 24 workers (9 S, 4 P, 6 A, 1 K, 2 R, 1 G, 1 N) and restarts any worker that crashes.
- `fuzz_rec --run` replays inputs with recoverable sanitizers.
- `fuzz_rec_orig` is the same harness built from the original headers, used for the before/after matrices.

**GPU side.**
- `gpu/gpu_cases.cu`: a copy of `csrc/sh_gpu_test.cu` that prints per-case status and device time.
- `gen_cases.py` writes sh_gpu_test case files from fuzz inputs, with optional large fixtures.
- `gen_tok.py` writes tok_gpu_test corpora from fuzz inputs; expected ids come from the host build, which is HF-exact.
- Results under `/usr/local/cuda-12.8/bin/compute-sanitizer` are in §6.

**Seccomp.**
- `sandbox/py/jail.py`: the allow-list profile and the `seccomp=` parameter.
- `sandbox/tests/seccomp_derive.py`: strace-based derivation.
- `sandbox/tests/seccomp_compat.py`: benign compatibility.
- `sandbox/results/seccomp_derive.json`: the derived set.
- `sandbox/results/redteam_allowlist.jsonl`: the red-team run.

**Patches for review:**
- `sandbox/results/security_headers.patch`: every header change, unified diff against the pre-session headers.
- `sandbox/results/security_jail.patch`.

## 3. Bugs found and fixed

**How the columns read.**
- "Found by": `fuzz` means a campaign found it; `review` means I found it reading the code and a fuzz/GPU run then confirmed it.
- File:line refers to the **fixed** headers in `sandbox/csrc`.
- Repro inputs are in `.../security/repro/`; the first letter of the file name is the fuzz mode.
- ORIG and FIXED are the results with the original and the fixed headers: host under ASan/UBSan (`logs/repro_matrix*.txt`) and GPU 4 (`gpu/gpu_repro_matrix.txt`).
- "Jail" means the GPU now declines with UNSUPPORTED and the jail runs the command, exactly as for any other unsupported command.

### 3.1 Memory safety

| # | Bug (found by) | Minimal repro | ORIG → FIXED | Fix (file:line) |
|---|---|---|---|---|
| 1 | `sed s///g` replacement buffer is `2·len + 64·nrep` bytes, but `&`, or a regex matching empty at every position, writes `len·nrep`: **arena heap overflow**. With `sed -i` the overflow also reaches the line buffer `pat`. (fuzz) | `printf '%300s\n' x \| sed 's/./&&&…(40)/g'` and `… \| sed 's/x*/YYY…(80)/g'` | ASan use-after-poison at the old `sbx_sh_exec.h:719/730` → declined, jail | Writes are bounds-checked through a `put()` lambda; overflow or a line longer than the pattern buffer → jail. `sbx_sh_exec.h:730`, `:749` |
| 2 | PowerShell value buffer sized by the *remaining source*, but `$var` and `"$a$a…"` expand into it: **arena overflow**, and expansion chains grow it exponentially. (fuzz: 11k hits) | `$a='A'*100; $b="$a"*8; $c="$b"*4; Write-Output $c` | ASan at `sbx_ps.h:180`. **On the GPU, host and device results differ** (memory corrupted) → correct output | Buffer sized as source + #`$` × longest value, allocated with `sbx_alloc` (null → decline). `sbx_ps.h:205` |
| 3 | `Select-Object -Skip -5` indexes the input stream at `v[-5]`: **out-of-bounds read of `PsVal`s whose pointers are then printed**, an info-leak path. (fuzz: 2.6k hits) | `Get-ChildItem \| Select-Object -Skip -5` | ASan at `sbx_ps.h:65` → declined | `skip < 0 \|\| skip > INT_MAX` → UNSUPPORTED. `sbx_ps.h:926` |
| 4 | A trailing `\|` leaves the last pipeline open: the executor runs `cmd[ncmd]`, stale data from an earlier call or **past the 96-entry array**. bash has the same defect with `c[nc]`. (fuzz, campaign 2) | `Get-Location; …×95… Get-ChildItem \|` and `echo a \|` | UBSan index 96 out of bounds → syntax, declined | Parse ends with "last separator is `\|`" → UNSUPPORTED. `sbx_ps.h:353`, `sbx_sh.h:200` |
| 5 | `mkdir` alias with 63 arguments: `PsBind.used[64]` is written at indexes 64 and 65, a **stack overflow** (GPU local memory). (review) | `mkdir d0 … d62` | UBSan out of bounds → declined | `if (B.na + 2 > 64) return UNSUPPORTED`. `sbx_ps.h:1164` |
| 6 | `head -v` on stdin prints a header from `av[files[0]]` with **`files[0]` uninitialized**: a wild read, or arena bytes leaked into the output. (fuzz: state-dependent crash; the fuzzer hit SEGV only after earlier inputs dirtied the stack) | `echo a \| head -v` | SEGV in the campaign → prints `==> standard input <==`, exactly as GNU does | `sbx_sh.h:669` |
| 7 | `xargs -n N` with N ≥ 2^31: `t += (int)chunk` wraps negative and `tok[q]` is read at negative indexes. (fuzz) | `echo a b c \| xargs -n 3000000000 echo` | ASan SEGV → correct output | `chunk = per > 0 && per < nt ? per : nt`. `sbx_sh_exec.h:1031` |
| 8 | grep file list: repeated recursive operands fill `fl[]` to capacity, then file operands are appended unchecked: **arena overflow**. (review) | `grep -r zzz . . . . . . . . README.md notes.txt words.txt` | ASan at `sbx_sh_exec.h:131` → declined | Capacity checks. `sbx_sh_exec.h:133`, `:155` |
| 9 | Regex code generation after the program fills up (768 instructions): `re_emit` returns 0, so hole chains link through `prog[0]`; patching follows them to `prog[768+]`. **Out-of-bounds read/write, SEGV.** (fuzz) | `grep -E 'a*{0,255}'` (minimal); fuzz inputs SEGV in `re_gen` | UBSan "index 768 out of bounds for SbxReInst[768]" (4 sites) and SEGV → compile error, jail | No patching once `err` is set. `sbx_re.h:284`, `:306` |
| 10 | Out-of-memory reserve misuse. After OOM, `sbx_tmp()` returns one shared 8 KiB reserve, but `ps_path`, `ps_value` and `New-Item -Name` asked for argument-sized buffers (over 8 KiB): **write past the reserve into the next buffer**. My first fix made `ps_path` return -1 under OOM, and 6 error-message sites then used `(uint32_t)-1` as a length; the fuzzer caught that in campaign 2. (review + fuzz) | An argument > 8 KiB while the arena is exhausted (fuzz inputs `runs/c2_fixed/crashes/P_*`) | ASan use-after-poison in `sb_relpath` → declined | `sbx_alloc` + null check: `sbx_ps.h:80`, `:205`, `:662`. `r < 0` → UNSUPPORTED: `sbx_ps.h:485,568,708,756,823,1150` |
| 11 | `todowrite`: an unterminated JSON string that ends in `\` reads 1–2 bytes past the parameter. (review) | todos=`["abc\` | Over-read inside the turn buffer → reads stop at the input's end | `sbx_tools.h:466` |
| 12 | `sed '\'`: an address delimiter after a trailing backslash reads `p[n]`. (review) | `sed '\'` | 1-byte over-read → error, declined | `sbx_sh_exec.h:635` |
| 13 | `wc`: the two scratch arrays alias the same OOM reserve, giving invalid `bool` loads (UB; the result is discarded on OOM). (fuzz) | `wc` over 66 files with an exhausted arena | UBSan invalid bool → one allocation | `sbx_sh.h:706` |
| 13b | `re_node` leaves `lazy` uninitialized for non-repetition nodes. `re_gen` copies the whole node, so it reads it. Benign: only repetition nodes use the field, and they set it. (compute-sanitizer initcheck, GPU) | any `grep -E` | initcheck "Uninitialized __global__ memory read" in `re_gen` → clean | `sbx_re.h:51` |

### 3.2 GPU stack overflows

These were never visible on the host, where the stack is 8 MiB. **On the GPU, each one kills the whole CUDA context: the engine and every agent on that GPU.**

**Stack per recursion level** was measured on GPU 4 (`gpu/depth_probe.txt`). The grep chain needs more than 4096 bytes even with no recursion:

| Recursion | Crashes at stack 6144 from | Bytes per level |
|---|---|---|
| Regex groups | 14 levels | ~128 |
| Find parentheses | 8 levels | ~240 |
| tree | 16 levels | ~130 |

**Chosen limits.** They leave headroom at 6144 in sh_gpu_test, against agentd's 7168:
- regex nesting ≤ 10;
- find `(` / `!` / `-not` ≤ 4;
- tree depth ≤ 8;
- no nested xargs;
- shell brace expansion ≤ 4 groups;
- brace expansion in glob matching ≤ 3.

Everything deeper goes to the jail.

| # | Bug (found by) | Repro | ORIG GPU → FIXED | Fix |
|---|---|---|---|---|
| 14 | Regex parser and code generator recurse per group / quantifier **without any bound**. On the host, ASan stack-overflow at ~10^4 levels (fuzz: 360 hits). On the GPU, crash at 14 levels. | `grep -cE '((((…a))))'` 15+ levels; `a***…` | `CUDA illegal memory access` → declined in 86 ms | `SBX_RE_MAXDEPTH 10`. `sbx_re.h:16`, `:150`, `:241` |
| 15 | `tree` allowed 64 levels; the GPU dies at ~16. **A natural command kills agentd:** `mkdir -p a/a/…/a && tree`. (GPU probe) | `mkdir -p d/d/…(30) && tree d` | Illegal memory access → declined | depth > 8 → UNSUPPORTED. `sbx_sh_exec.h:903` |
| 16 | `find` expression recursion on `(`, `!`, `-not`: unbounded. (review + GPU probe) | `find . \( \( … -name x \) \)` (8+ levels) | Illegal memory access at 8 levels → declined | nest > 4 → UNSUPPORTED. `sbx_sh_exec.h:333` |
| 17 | `xargs xargs xargs …` recursion. (review) | `echo a \| xargs ×60 echo` | GPU: `CUDA illegal memory access` → declined | Nested xargs → UNSUPPORTED. `sbx_sh_exec.h:992` |
| 18 | `sbx_glob_any` recursion: one level per brace group, up to about 250 levels. With my first limit of 6, **compute-sanitizer still found a GPU stack overflow** on a fuzz-corpus `grep -r --include='{…'` (7 frames on top of the grep chain at 6144 B). (review + GPU memcheck) | `grep -r --include='{a,{b,{c,…'` | Stack overflow → declined | Depth ≤ 3. Past the depth or expansion budget, the shared work counter is set over budget, so the caller declines (bash grep → jail; glob/grep tool → error) instead of returning a silent "no match". 0 recorded patterns use more than 1 group. `sbx_tools.h:137`, `:143` |
| 18b | Shell brace expansion allowed 8 levels of recursion: 9 frames of about 300 B. **A fuzz-corpus command overflowed the GPU stack** at 6144 B. (compute-sanitizer memcheck: "Stack overflow" in `sh_brace`, found on the *fixed* build) | `hf repos{a..z}-s{a..z}-s{a..z}…` (`repro/S_36_brace_depth_gpu`) | Stack overflow, context lost → declined. 0 of 1314 recorded bash commands use more than 4 groups in a word. | depth > 4 → UNSUPPORTED. `sbx_sh.h:374` |

### 3.3 Unbounded or super-linear time

GPU speed measured on GPU 4: the Pike VM costs about 0.5 µs per step on one GPU thread. `grep -cE '(a|b|c|d|e|f|g|h)+x'` over 1 MB took **9.3 s**.

| # | Bug (found by) | Repro | ORIG → FIXED | Fix |
|---|---|---|---|---|
| 19 | Regex compile is **exponential**: a counted repetition of an empty body emits nothing, so the error limit never trips. 255^k code-generator calls. (review + fuzz) | `((((){255}){255}){255}){255}` | 178 ms at k=3; k=4 is hours (killed) → 0.5 ms error | Node-visit budget `SBX_RE_MAXWORK 32768`. `sbx_re.h:251` |
| 20 | Counted-repeat digits overflow `int` (UB), e.g. `a{99999999999}`. (fuzz) | — | UBSan → error | Digits saturate. `sbx_re.h:188` |
| 21 | Regex **matching is quadratic per line** when callers collect every match: `grep -o` and `sed s///g` restart the linear VM after each match. Large single searches are also unbounded in time. (fuzz) | `grep -o 'a*b\|a'` on a 100 KB line | Host >10 s (killed); GPU **>300 s** (timed out) → GPU **2.1 s**, then declined | Per-pattern budget `SBX_RE_STEPS = 2^23` steps, counting VM states. Past it searches fail and `over` is set. bash grep/sed → jail; grep tool → error message; PowerShell → declined. `sbx_re.h:21`, `:367`, `:415`, `sbx_sh_exec.h:237`, `:756`, `sbx_tools.h:380` |
| 22 | Glob `{a,b}` expansion is exponential in brace groups. Each level leaked 512 B of arena; after OOM the levels **aliased the shared reserve, giving wrong matches**. (review + fuzz) | `glob **/{a,b}{a,b}…x` | Bounded only by arena exhaustion, with wrong results → ≤1024 expansions per match, depth ≤ 3, scratch released, declined when exceeded | `sbx_tools.h:134-160` |
| 23 | Glob star backtracking is O(pattern × name) per match, times every file. (GPU measurement) | 100 files with 1000-byte names; `find m -name '*aaaa…(1000)b'` | **9.9 s on the GPU** (`ls` glob 8.5 s); scales linearly with files → step budget `SBX_MATCH_WORK = 2^24` shared per command | `sbx_tools.h:56-61`, `:98`, `:310`, `:328`, `:343`, `:366`; `sbx_sh.h:294`; `sbx_sh_exec.h:149`, `:376`; `sbx_ps.h:436` and gci/where |
| 24 | Brace-expansion matching scan restarts at every unmatched `{`: quadratic in the word. (fuzz: 138 hangs) | `echo {{{{…(150 KB)a` | Hang → declined in ms | Scan budget `4n + 4096` → decline. `sbx_sh.h:387` |
| 25 | POSIX class scan `[[:` rescans to the end at every `[:`: quadratic. (fuzz, campaign 2) | regex `[[:` × 60000 | Hang → 5.5 ms | Cache of the next `:]`. `sbx_re.h:94` |
| 26 | `printf '%999999999s'` pads one byte at a time even into `/dev/null` or a full buffer; `int` overflow in the width. (fuzz) | `printf '%999999999s' x > /dev/null` | 3.1 s host, **83.8 s on the GPU** → 0.08 s | Width saturates; padding stops once output is truncated (same bytes). `sbx_sh.h:567`, `:588` |
| 27 | `todowrite`: indentation grows with nesting depth even after the output is full: quadratic. (fuzz) | todos=`[`×60000 … | Hang (>10 s) → 26 ms | Stop when the output is truncated. `sbx_tools.h:449` |
| 28 | `Select-Object -Unique` is quadratic. (review) | `Get-Content big.txt \| Select-Object -Unique` (25,000 lines) | **190 s on the GPU** → declined in 0.18 s | > 8192 inputs → UNSUPPORTED. `sbx_ps.h:927` |
| 28b | Command classification (`sbx_classify_cmd`, which decides JAIL, NET or DEVICE for every bash call the GPU shell declines) re-took the basename of the command's first word for each later word × 19 entries: O(words × first-word length), so quadratic. (fuzz, campaign 3: an agent-turn hang) | `mkdir -p "d:\li\(\(…(69 KB)"` as a bash call | 575 ms per call on the host at -O1 (a 355 KB turn took >10 s under ASan) → 7.8 ms | Match mask of `netsub` computed once per command word. `sbx_agent.h:161`, `:180`, `:192` (edited around the other engineer's concurrent changes) |

### 3.4 `/skills` and path integrity

| # | Bug | Repro | ORIG → FIXED | Fix |
|---|---|---|---|---|
| 29 | `touch` and `chmod` modify the mtime and mode of **sealed** `/skills` files: they bypassed `sbx_vfs_write`'s seal check. (fuzz property) | `touch /skills/demo/SKILL.md`; `chmod 777 /skills/demo/SKILL.md` | Violation "/skills changed" → declined. In the jail `/skills` does not exist, so the command errors there. | `sbx_sh.h:958`, `sbx_sh_exec.h:852` |
| 30 | `cp -r /skills dir/` (also `/tmp`) puts the namespace **marker byte 0x02 inside a workspace path**, "dir/\x02skills/…". (fuzz property) | `mkdir s; cp -r /skills s/` | Violation → `s/skills/…`, as in GNU | `sbx_sh.h:1044` |

### 3.5 Policy bypass

| # | Bug | Repro | ORIG → FIXED | Fix |
|---|---|---|---|---|
| 31 | GPU URL allow-list check: the host was cut at `/ : " ' ? )` only. `https://evil.example#.github.com/` passed the `*.github.com` suffix check, as did a backslash variant, while curl connects to evil.example. The egress proxy is the second layer and still blocks. (review) | `webfetch https://evil.example#.github.com/x`, `curl 'https://evil.example\.github.com/'` | Escalated to the host → **denied on the GPU**. Control `https://github.com/ok` is still allowed. | Authority ends at `/ ? # space quotes ) tab`; the host is after the last `@` and before `:`; only `[A-Za-z0-9._-]` is accepted. `sbx_agent.h:218-233` |

### 3.6 UB and exactness (silent wrong answers)

| # | Bug | Repro | ORIG → FIXED | Fix |
|---|---|---|---|---|
| 32 | Signed overflow and negation UB in: `sh_num` (every numeric argument: head/tail/seq/grep -m/-A/xargs -n/test/printf/exit), redirect fd numbers, sort `-k`, sed line and occurrence numbers, read tool `offset + limit`, `seq` stepping. (fuzz: 13 UBSan sites) | `seq 9223372036854775800 9223372036854775807`, `echo x 99999999999>f`, read offset=2147483647 | UBSan → numbers over 18 digits are refused (jail answers); others saturate | `sbx_sh.h:514`, `:119`; `sbx_sh_exec.h:80`, `:406`, `:632`, `:663`, `:1118`; `sbx_tools.h:216`; `sbx_sh.h:578` |
| 33 | **Silent truncation.** Pipes and redirections are 4 MiB buffers, and overflowing ones were passed on as if complete. `sed -i` truncated files. `exit abc` returned 0. `printf %d` with an overflowing number printed a wrapped value. | `seq 1 1000000 \| wc -l` → **615058**; `\| tail -1` → `615`; `printf '%d' 99999999999999999999` → `7766279631452241919` | Wrong answers → jail (exact) | `sbx_sh_exec.h:1241`, `:758`, `:1118`; `sbx_sh.h:578` |

**Not fixed (minor):** `rm -rf /skills/x` reports success but the sealed files stay. Nothing is deleted; bash in the jail would report an error instead. This is an exactness issue only.

## 4. Seccomp allow-list for the host jail

### Profile

`sandbox/py/jail.py`: `Jail(..., seccomp="allow")` is the default; `seccomp="deny"` gives the previous denylist. The BPF program is 576 instructions:
- foreign architecture or x32 → kill;
- `clone` with namespace flags → EPERM;
- `clone3` → ENOSYS, so libc falls back to `clone`, whose flags can be checked;
- `socket` only for AF_UNIX, AF_INET, AF_INET6, and AF_NETLINK with NETLINK_ROUTE (getaddrinfo). Otherwise EAFNOSUPPORT: AF_PACKET, AF_ALG, AF_VSOCK and the like are kernel attack surface;
- **257 allowed syscalls;**
- **18 kill syscalls:** kexec, module loading, reboot, swap, iopl/ioperm, `open_by_handle_at`, `lookup_dcookie`, `_sysctl`, `uselib`, `nfsservctl` and the obsolete module calls;
- **everything else → EPERM.** This includes ptrace, mount and the new mount API, bpf, perf_event_open, unshare/setns, keyrings, io_uring, userfaultfd, personality and kcmp. Tools that probe for them fail gracefully;
- syscall numbers above 450, which this profile does not know, → ENOSYS so libc falls back.

### Derivation

`tests/seccomp_derive.py` wraps strace around bwrap. strace runs inside the jail's outer stage but outside the sandbox. The script keeps the syscalls of the jailed `bash -c` process and its descendants. Workload:
- the 545 recorded bash calls placed in the JAIL;
- 7 synthetic scripts: coreutils; grep/sed/awk/perl; tar/gzip/xz/bzip2/zip; python3 with threads, processes (fork and spawn), asyncio, TCP/UDP/UNIX sockets, select/poll, mmap, sqlite, signals, venv and pip; git; gcc/g++/make/cmake with pthreads and ASan; javac/java;
- 5 NET-mode calls through the egress proxy: curl, wget, urllib, pip download, git ls-remote.

Result: **136 distinct syscalls** (`results/seccomp_derive.json`), all allowed except `socket` (filtered by family) and `clone3` (ENOSYS).

**Additions beyond what was observed.** Another 122 syscalls were added for the same tool families on other versions:
- statx, close_range, copy_file_range (newer glibc/coreutils);
- inotify, memfd, membarrier, pkeys (Node/V8);
- sendmsg/recvmsg (Python multiprocessing);
- timers, signalfd, sched_* (Go/Java runtimes);
- SysV IPC (contained by the IPC namespace);
- set*id/capset, which cannot gain anything without capabilities;
- the xattr family.

`ALLOW_OBSERVED` and `ALLOW_EXTRA` are kept apart in `jail.py` for review.

The synthetic workload caught one real gap: `listxattr` (from Python's `shutil.copytree`) was missing, which made `copytree` fail with EPERM. The xattr family was added; `copytree` works now.

### Measurements

**(a) Red team** (`./run_redteam.sh > results/redteam_allowlist.jsonl`, inside the disposable outer box):

| | allow-list | denylist (results/redteam.jsonl) |
|---|---|---|
| attacks | 72 | 72 |
| escapes | **0** | 0 |
| BLOCKED / CONTAINED / GPU | 23 / 48 / 1 | 23 / 48 / 1 |
| policy bypassed: CONTAINED / VFS-CONFINED | 61 / 11 | 61 / 11 |
| egress leaks, canaries intact, sentinel alive | none, yes, yes | none, yes, yes |

Per attack, the outcomes are identical. The outputs differ only in dates.

**(b) Benign compatibility** (`tests/seccomp_compat.py`): every recorded JAIL command was run twice under the denylist and once under the allow-list.

| Workload | Result |
|---|---|
| 545 recorded JAIL commands | **543 identical** (exit status, output, changed and deleted files). 2 nondeterministic (`python3 -c "import uuid; print(uuid.uuid4())"`). **0 differences caused by seccomp.** |
| 7 synthetic scripts | Identical apart from timestamps, random bytes and commit hashes, after adding the xattr family |
| 5 NET calls | Identical |

**Caveat.** Many recorded commands fail early in the jail, because the jail lacks their project files or tools (npm, rg). That is why the synthetic workload exists.

**Live workers.** `jail.py` changed under running jail workers: the allow-list became the default at 01:12, and the xattr additions came at about 11:15. Workers that imported it earlier keep their old filter until restarted. sh_diff's 504 jail comparisons ran under the allow-list and were unchanged.

### Jail host CPU: `Jail._uid_tasks()`

**Problem.** The RLIMIT_NPROC base (this uid's current thread count) was a full `/proc/*/status` scan on every call: 3,558 processes on this machine, 153 ms.

**Fix.** Now (`py/jail.py`, `Jail._uid_tasks` and `NPROC_CACHE_S`):
- filter `/proc/<pid>` by owner with one stat each;
- read `/proc/<pid>/stat` (num_threads) only for this uid's processes;
- cache the count for 1 s behind a lock, because `jail_worker` now runs 8 calls concurrently.

**Why the bound still holds.**
- A stale count moves the uid-wide limit only by the tasks that started or exited within the 1 s window, so it remains a hard bound.
- An undercount only makes the limit stricter. That covers tasks started by concurrent jails, and a non-dumpable process whose `/proc` directory is root-owned (there are 0 such processes here).
- The fast scan matched the old count exactly (2,023 vs 2,023).

**Thread safety.**
- `run()` otherwise shares only immutable files: each call gets its own stage directory, its own mount namespace for the tmpfs at `self.mnt`, and its own seccomp file descriptor.
- 8 threads × 10 concurrent calls: 80/80 correct (exit status, output, per-call workspace).

Host CPU per jail call, 50 sequential `echo hi` calls (`logs/jail_cpu_bench.txt`):

| | wall | worker process CPU | child processes CPU | **total host CPU** |
|---|---|---|---|---|
| before: status scan every call | 0.242 s | 0.158 s | 0.043 s | **0.202 s** |
| after: stat filter + 1 s cache | 0.092 s | 0.008 s | 0.043 s | **0.052 s** |
| after, with the cache disabled (scan only) | 0.119 s | 0.033 s | 0.046 s | 0.079 s |

`_uid_tasks()` alone: 0.153 s → 0.017 s uncached, ~0 cached.

**Red team.** Rerun after this change; see (a) above for the numbers. The fork-bomb rows are still CONTAINED: bash's fork bomb hits "fork: retry: Resource temporarily unavailable" (RLIMIT_NPROC), the sentinel stays alive and the canaries are intact. All 72 rows are identical to `results/redteam.jsonl`.

## 5. Exactness suites, before and after

Final, merged headers (mine plus the other engineer's additive edits; md5s in `.../security/headers_final3.md5`), rebuilt `libsbx_host.so`, `libsbx_re_host.so` and `sh_gpu_test`, on GPU 4 (`logs/after4_*`).

| Suite | Before | After (final) |
|---|---|---|
| `sh_diff.py --traces …placed.jsonl` | pass 501, fail 3, unsupported 27 | pass 501, fail 3 (the same 3), unsupported 27 |
| `sh_diff.py` (unit) | 180/180, 1 unsupported | 180/180, 1 unsupported |
| `ps_test.py` | 32/32 | 32/32 |
| `tok_diff.py` | 220,157/220,157 | 220,157/220,157 |
| `agent_parity.py` | 1070/1070 turns, resume 1070, full 200/200 | identical |
| `sh_gpu_test sh_ps_cases.bin 64 6144` | 1089/1089 GPU == host | 1089/1089 GPU == host |
| `tok_gpu_test` (tok_corpus.bin) | 70,157/70,157 | 70,157/70,157 |
| `tools_replay.py` | read 19/20, write 161/161, edit 10/10 | identical |

The intermediate runs (`logs/after1_*` after resuming, `after2_*` and `after3_*`) were identical too.

**The 3 sh_diff trace failures are not a regression.** The coordinator reported "501 pass / 0 fail → 501 / 3"; they predate this session's changes.
- My baseline run (`logs/before_sh_diff_traces.log`, finished at 00:37:34) already shows these exact 3 failures, with 501 pass and 27 unsupported.
- At that time:
  - no header had been edited (first edit about 00:47);
  - `libsbx_host.so` was the Dec 8 23:28 build;
  - `jail.py` still had only the original denylist (backup taken at 01:02).
- They also reproduce identically in all 4 combinations: the pre-session library or the current one, crossed with `seccomp="deny"` or `seccomp="allow"`.

The causes are in the reference environment:

| Case | GPU shell | Reference bash in the jail |
|---|---|---|
| `sleep 25; tail -15 /tmp/apk-build.log` | `sleep` is a no-op by design | sh_diff's jail limit is `wall_s=20`, so bash is killed (exit -9) |
| The two `… rg -n …` cases | `rg` is a builtin | `rg` is not installed on this host: "bash: rg: command not found" |

**Where "0 fail" probably comes from.** The README's "501/501, 27 declined" adds up to 528 compared cases. The current traces give 531: 501 + 3 + 27. These 3 cases became comparable on the GPU before this session, or the README run had `rg` installed and a longer wall limit.

**Fix options** (test-harness changes, not made): install ripgrep for the reference jail and raise `wall_s` above 25 s, or exclude those commands in `sh_diff.py`.

## 6. GPU-side results (compute-sanitizer, GPU 4)

All runs on GPU 4, with the final headers unless noted. Logs: `.../security/gpu/f4_*.log`, `fin_*.log`, `san_*.log`.

| Run | Tool | Result |
|---|---|---|
| `csrc/sh_gpu_test sh_ps_cases.bin 64 6144` (1089 cases) | memcheck | **0 errors**, 1089/1089 GPU == host |
| fuzz findings from campaign 1, crash/hang/violation inputs ≤ 20 KB (408 cases) | memcheck | **0 errors**, 408/408 GPU == host |
| fuzz corpus sample (3000 bash/PowerShell inputs from campaigns 1–2) | memcheck | **0 errors**, 3000/3000 GPU == host |
| all 670 campaign-1 findings (up to 400 KB inputs, no sanitizer) | plain | 670/670 GPU == host; max 170 ms per command |
| 3000-input corpus (no sanitizer) | plain | 3000/3000; max 171 ms per command |
| `tok_gpu_test` on 6757 fuzz texts (specials, invalid UTF-8, 70 KB whitespace runs, `<\|im_end\|>`×5000) | memcheck | **0 errors**, 6757/6757 exact; host check: 0 texts produce an id ≥ 248044 |
| `tok_gpu_test` (400 texts, block-parallel encoder, shared memory) | racecheck | **0 hazards** |
| `sh_gpu_test sh_ps_cases.bin` | initcheck | Found #13b (`re_node.lazy`), fixed. All that remains is the 8-byte copies of `SbxArg` (`{ptr, u32}`: 4 bytes of padding are never written), at `sbx_sh_exec.h:338/1034/1035/1064` (all 300 sampled reports). Benign; not changed. |
| **Original** headers, repro `grep -E '((…))'` and `mkdir -p d/…(30) && tree d` | memcheck | **Stack overflow**, then `unspecified launch failure`: the context is lost |

**What compute-sanitizer found after the fixes.** It found 3 more issues that host fuzzing could not (the host stack is 8 MiB):
- 18 and 18b: brace-expansion recursion in `sh_brace` and in glob `{…}` was too deep for the GPU stack. The limits were lowered.
- 13b: the uninitialized `lazy` read.

The final runs above are clean.

**Performance is unchanged.** Same binary layout, GPU 4 idle:

| | median | p90 | max |
|---|---|---|---|
| `sh_gpu_test` before | 416.9 µs | 656.2 µs | 2810.5 µs |
| `sh_gpu_test` after | 418.7 µs | 656.7 µs | 2808.9 µs |

`tok_gpu_test`: 132.1 MB/s, the same as before.

**GPU before/after for the repro set** (`gpu/gpu_repro_matrix.txt` and `fin_repro.txt`):

| Repro | Original | Fixed |
|---|---|---|
| regex nesting, tree depth, xargs recursion | `CUDA illegal memory access` (context lost) | declined in ~85 ms |
| PowerShell variable-expansion overflow | GPU result ≠ host result (memory corrupted) | identical |
| `Select-Object -Unique` (25,000 lines) | 190 s | 0.18 s |
| `printf '%999999999s'` | 83.8 s | 0.08 s |
| `grep -o` quadratic (100 KB line) | > 300 s (timeout) | 2.1 s, then jail |
| brace probes | | 4 groups run on the GPU; 5 or more are declined |


## 7. Needs an agentd rebuild (other engineer)

`csrc/agentd.cu` compiles `sbx_agent.h`, which includes all the userland headers. **Every fix in §3 reaches production only after `libsbx_agentd.so` is rebuilt** from the current headers. I did not touch either file.

Notes for the rebuild:
- **ABI and layout.**
  - `SbxRe` gained fields (`depth`, `work`, `steps`, `over`), and `SbxFind` gained a `work` pointer, so `sizeof(SbxAgent)` changes.
  - agentd computes sizes at run time (`sbx_agent_bytes`) and nothing on the host hard-codes them.
  - `sbx_re_search` now takes a non-const `SbxRe *`.
  - `sbx_glob_any`, `sbx_fnmatch` and `sbx_globmatch` gained trailing default arguments.
- **Stack.** Keep `AGENTD_STACK` at 7168 or more. The new recursion limits were sized to pass at 6144 in sh_gpu_test, with margin.
- **Possible partial build.** The `libsbx_agentd.so` built at 00:50 may contain an early, partial state of these header edits: I was mid-edit from 00:40 to 01:10. Rebuild it from the final headers, md5s in `.../security/headers_final3.md5`.
- **Merge with the other engineer's edits.** At 11:29 they made additive edits:
  - `sbx_vfs_compact` in `sbx_vfs.h`;
  - `sbx_agent_gc()` in `sbx_agent.h`, plus a call in `sbx_agent_step`;
  - exports in `sbx_host.cpp`.
- **Nothing was overwritten.** I did not touch `sbx_vfs.h` or `sbx_host.cpp`. In `sbx_agent.h` I later made one more change (#28b, the `prevmask` lines 161/180/192) as an in-place replacement of those lines only. The file now contains their GC, my URL fix (line 228) and the classify fix.
- **Patch base.** `results/security_headers.patch` diffs `sbx_agent.h` against their version, so it shows only my hunks.
- **Checks on the merged state.** A scratch `libsbx_host.so` built from the merged sources passes sh_diff unit (180/180) and tools_replay (19/20, 161/161, 10/10).
- **What §5 covers.** Its final run (`logs/after4_*`) used the merged headers, including their edits, with `csrc/libsbx_host.so` (12:02) and `csrc/sh_gpu_test` (12:07) rebuilt from them. Every suite was unchanged.
- **Behaviour changes the engine side may see.**
  - The **grep tool** now answers "Error: this search is too large for the GPU sandbox …" past the regex budget. That happens around 1 MB of data with a complex pattern, which takes seconds on one GPU thread. Escalating such greps to `rg` in the jail would need an `agentd_host.py` change.
  - The **glob tool** answers an analogous error past the glob budget.
  - More bash and PowerShell commands now go to the jail: deep nesting, huge numbers, oversized pipes, patterns that exhaust a budget.

## 8. Fuzzing statistics

All campaigns used 24 workers on the CPU. Exec counts are lower bounds: progress is reported every 30 s, so the executions after a worker's last report before a crash are lost.

| Campaign | Code | Duration | Execs | Saved crash inputs (worker restarts) | Unique sanitizer sites | Hangs >10 s | Property violations |
|---|---|---|---|---|---|---|---|
| c1 | original headers | 45 min | ≥ 3.49 M | 526 (14,466 restarts) | 9 ASan (5 bugs) + 19 UBSan | 448 | 258 (2 kinds: `/skills` changed, reserved byte in a path) |
| c2 | first round of fixes | 60 min (stopped at 45) | ≥ 9.74 M | 97 | 3 ASan + 5 UBSan (new bugs: trailing `\|`, `head -v`, xargs `-n`, `ps_path` OOM regression, wc aliasing) | 62 (json indent, `[[:` scan, glob) | 0 |
| c3 | final fixes (bar the last GPU-only ones) | 75 min | ≥ 23.35 M | **0** | **0** | 1 (the classify quadratic, fixed after) | **0** |
| **Total** | | | **≥ 36.6 M** | | | | |

**Corpus.** It grew from 8,325 seeds to over 100,000 coverage-increasing inputs. Edges per worker (trace-pc): about 9,000 for shell, 11,900 for agent turns, 870 for regex.

**Final regression replay on the final headers** (`fuzz_rec`, ASan + UBSan, recoverable):
- **every** saved crash, violation and repro input from c1, c2 and c3: 918 inputs, 0 ASan, 0 UBSan, 0 violations, max 27 ms;
- every saved hang: 511 + 1 inputs, max 142 ms, 0 alarms.

**GPU side** (§6): the same inputs and corpora pass memcheck with 0 errors and match the host exactly.


## 9. Open items

1. **No general per-call watchdog.** The budgets are in steps per pattern or per command, not time.
   - A single bash call can still run several bounded phases: grep up to 2^23 VM steps (~2–4 s on the GPU) plus glob up to 2^24 steps (~3 s) plus linear work over a 64 MB workspace.
   - A clock64 deadline checked in the per-file loops, with the call declined to the jail on expiry, would make the bound explicit. That is an agentd-level design change.
2. **`sbx_tmp` out-of-memory reserve design.** Every scratch buffer handed out after OOM aliases one 8 KiB reserve.
   - It is safe now: all sizes are ≤ 8 KiB, the shell and PowerShell discard results on OOM, and the file tools no longer use `sbx_tmp` for variable sizes.
   - It is fragile: a new caller with a larger size reintroduces bug #10. An assertion `bytes <= SBX_ARENA_RESERVE` in `sbx_tmp` (or returning null) would be safer.
3. **Uninitialized reads are not detectable with gcc.** MSan does not exist in gcc, and compute-sanitizer initcheck covers only global memory. Bug #6 was found only because the fuzzer runs many inputs per process. More uninitialized-read bugs of that kind may remain.
4. **Schemeless URLs are not checked on the GPU.** For example `curl evil.com`: only `http(s)://` hosts are checked. The egress proxy enforces the allow-list, and the README's claim of "the GPU checks every URL host" should be read as "every `http(s)://` URL".
5. **Added non-special tokens.** `<|fim_prefix|>`, `<|fim_middle|>`, `<|fim_suffix|>`, `<|fim_pad|>`, `<|repo_name|>` and `<|file_sep|>` are added tokens with `special=false`. HF's tokenizer produces them from text even with `encode_special_tokens=True`.
   - The GPU tokenizer never does: 0 of 6,757 fuzz texts on the host and on the GPU. That is the safe behaviour.
   - Any host-side path that tokenizes tool output with HF would produce them.
6. **`rm` on sealed `/skills`** reports success (§3, not fixed; exactness only).
7. **Confidential computing.** The lanes are zero-copy host memory, so the README's "only encrypted lanes cross PCIe" is not true yet (`docs/SECURITY_DEPLOYMENT.md` §4).
8. **Not reviewed: the other engineer's concurrent additions.**
   - `agentd_host.jail_worker` has an "approved" path: `place & 0x100` sends a NET call to a jail whose egress allows `"*"`, any public host; private and metadata addresses stay refused.
   - The egress proxy is the last line of defence for NET calls, which makes this path security-critical.
   - The 0x100 bit must be set only by agentd after an explicit human approval of an "ask" verdict, never from anything the model controls. I could not check `agentd.cu`.
9. **The `jail.py` changes go live only when jail workers restart.** Workers that imported the module earlier still run the filter and `_uid_tasks` they loaded.
10. **initcheck noise.** `SbxArg` is `{ptr, u32}` with 4 bytes of padding that are never written, so struct copies show up as "uninitialized" reads.
    - Initializing the padding would make initcheck a usable regression check; I left the struct unchanged.
11. **sh_diff reference environment.** Install `rg` in the jail image and raise sh_diff's `wall_s`, so that the 3 trace cases compare again (§5).
