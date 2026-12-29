// gcpu-core engine: a GPU-resident inference loop around library-captured model graphs.
//
// One host launch starts this graph; after that the GPU runs everything:
//
//   WHILE (not stopped) {
//       sample_kernel   : sample a token for every logits row of the previous step (greedy / Gumbel-max)
//       sched_kernel    : bookkeeping of the previous step (publish tokens, end / park turns, cache full KV
//                         blocks), requests from the shared ring (submit, resume, cancel), KV blocks for waiting
//                         requests (prefix-cache lookup, LRU eviction, preemption of parked agents), continuous
//                         batching (a decode step, or a mixed step: decode rows + prefill chunks packed varlen),
//                         write the library's input buffers in place, select exactly one model graph
//       IF(g0){ library graph 0 }  IF(g1){ library graph 1 } ...   (decode buckets, mixed token budgets)
//   }
//
// Tensor parallel (tp_size > 1, one process per GPU): rank 0 runs the loop above. After choosing a step it also
// publishes the step's plan (graph, model-ABI inputs) in its own device memory; every other rank runs
//
//   WHILE (not stopped) { follow_kernel: wait for the next plan over NVLink, copy it into this rank's model-ABI
//                         buffers ; IF(g0){ graph 0 shard } ... }
//
// The graphs' all-reduces keep the ranks in lockstep: rank 0 cannot finish step k (and so cannot overwrite
// plan k) before every rank has entered step k's collectives, which is after it copied plan k.
//
// The library (HF transformers, vLLM, ...) owns the model math and the KV tensors. gcpu owns the request
// lifecycle and the KV *block indices* it hands to the library through block_table / slot_mapping.
//
// Requests are agents. A slot keeps the request's whole token history; KV is valid for a prefix of it. A turn
// ends at a stop token or max_new; with GCPU_REQF_PARK the slot stays (KV kept) until RESUME appends a tool
// result and the next turn starts with a prefill of only the new tokens.
//
// Prefix cache: every full KV block (prompt or generated) is published in a GPU hash table keyed by a hash of
// its whole token prefix, and verified exactly on lookup (block tokens, parent block and the parent's
// allocation generation), so a hash collision can only cause a miss. Blocks nobody holds stay cached in an LRU
// ring until their space is needed. When free + evictable blocks are not enough, parked (idle) agents are
// preempted, lowest priority first: their blocks become ordinary cached blocks, and on resume the request finds
// them again by lookup (recomputing only what was evicted).
#include "abi.h"
#include "../../sandbox/csrc/sbx_net_crypto.h"

#include <cuda/atomic>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#define MAXB 256                // max rows (sequences) per step
#define MAXLOG 1024             // max logits rows per step (a VERIFY step has one per token)
#define MAX_NGRAM 8             // hybrid: max n-gram context tokens per row
#define MAX_TP 8                // tensor-parallel ranks
#define MAX_DRAFT 7             // draft tokens per row at most
#define MAX_SLOTS 256
#define MAX_CK 1024             // hybrid prompt cache: checkpoints
#define MAXCP 512               // pages copied per iteration (snapshots and restores)
#define ADMIT_PER_ITER 64       // request records consumed per loop iteration at most
#define ALLOC_PER_ITER 64       // waiting requests given KV per loop iteration at most
#define SCHED_THREADS 256
#define NWARPS (SCHED_THREADS / 32)
#define SAMPLE_THREADS 256
#define SAMPLE_SPLIT 16         // blocks per logits row; the scheduler merges the partial argmaxes
#define NONE32 0xFFFFFFFFu
#define HT_EMPTY 0ull
#define HT_TOMB 1ull
#define MODP 0x1FFFFFFFFFFFFFFFull   // 2^61 - 1: prefix hashes are polynomials mod this prime

enum { SLOT_FREE = 0, SLOT_WAIT = 1, SLOT_RUN = 2, SLOT_PARKED = 3 };
enum { OP_NONE = 0, OP_DECODE = 1, OP_MIXED = 2, OP_VERIFY = 3 };

// One request. hist[0, len) is its token history (prompt, appended tool results, sampled tokens); KV is valid
// for positions [0, kv). The next model input is hist[kv, len): one token is a decode row, more a prefill chunk.
struct Slot {
    uint64_t req_id, deadline, pfx;   // deadline: globaltimer ns (0 = none); pfx: prefix hash through block cached-1
    uint64_t t_ready;                 // globaltimer when the request (or its latest turn) arrived
    uint32_t state, len, kv, nblocks, cached;   // cached: leading blocks already published in the prefix cache
    uint32_t max_new, gen, priority, flags, cancel, order, park_order;
    uint32_t lane;                    // client lane the request came from (its tokens go to that lane's ring)
    uint32_t owner;                   // lane that submitted it: only that lane may RESUME or CANCEL it
    uint32_t epoch;                   // the owner lane's client at submission (State.lane_epoch): its tenant scope
    uint32_t ckpt;                    // hybrid prompt cache: checkpoint the state after this many tokens (0: none)
    uint32_t ckpt2;                   //   and at the end of the prompt (whole blocks): the next turn of a conversation
                                      //   starts with this prompt, so it resumes from there instead of the start
    uint32_t begun;                   // this turn's prefill has run a step (prefill order: never overtaken then)
    float acc;                        // speculation: running acceptance rate of this request's drafts
    float acc_n;                      //   and the tries it stands for (at most spec_win)
    uint32_t rot;                     // hybrid: rotation of the slot's state blocks (0: vLLM's num_accepted scheme)
    uint32_t nacc;                    // hybrid + speculation: tokens accepted by the slot's last step (1 + drafts)
    uint32_t hidx;                    // EAGLE: row of the target hidden buffer holding this request's last valid
    uint64_t hstep;                   //   position, valid while hstep == the last step's id
    float temperature;
    uint32_t seed, n_eos, top_kp;
    uint32_t eos[GCPU_MAX_EOS];
};

struct State {
    uint32_t op, graph, nrows, ntok, rr, last_was_mixed, kv_top, admit_counter, park_counter;
    uint32_t lru_head, lru_tail, n_evictable, ht_live, ht_tombs;
    uint32_t lane_rr;             // lane the next admission round starts from (round-robin)
    uint64_t lane_off_seen;       // bit c: lane c had no client (tok_head OFF) at the last iteration
    uint32_t lane_epoch[GCPU_MAX_CLIENTS];   // clients lane c has lost: a new client is a new tenant
    uint64_t iters, plan_seq;    // plan_seq: tensor-parallel plans published
    uint64_t step_id;            // model steps launched
    uint32_t dbi, dk_run;        // EAGLE: draft bucket of the step in flight, draft replays it runs
    uint32_t skip0;              //   its first drafts come from the last step's draft-head pass (no first replay)
    uint32_t cu_this;            //   the step in flight is a DECODE/VERIFY step of greedy rows only (b.cu_greedy)
    uint64_t req_head[GCPU_MAX_CLIENTS], tok_tail[GCPU_MAX_CLIENTS];
    uint64_t rec_since[GCPU_MAX_CLIENTS];   // globaltimer when a lane's next record was first seen incomplete
    uint32_t rows[MAXB];          // slot of each row of the step in flight
    uint32_t row_n[MAXB];         // tokens of each row (1 for a decode row)
    uint32_t row_p0[MAXB];        // position of the row's first token
    uint32_t row_qs[MAXB + 1];    // token offset of each row (query_start_loc)
    uint32_t row_sample[MAXB];    // 1: the row's logits are sampled (its chunk reaches the end of the history)
    uint32_t row_d[MAXB];         // draft tokens in the row (VERIFY steps; 0 otherwise)
    uint32_t row_lg[MAXB];        // the row's first logits row (it has 1 + row_d of them)
    uint32_t nlog;                // logits rows of the step in flight
    // sampling parameters per logits row (written with the model inputs; the same for every rank)
    float lg_temp[MAXLOG];
    uint32_t lg_seed[MAXLOG], lg_step[MAXLOG], lg_on[MAXLOG], lg_top_kp[MAXLOG];
    uint32_t lg_tok[MAXLOG];      // one GPU: the token sampled for each logits row of the step that just ran (pick_kernel)
    uint64_t t_sample;            // globaltimer at the start of the last sample kernel (= end of the model step)
    uint64_t t_end;               // globaltimer at the end of the last sched kernel (= start of the model step)
    uint64_t t_fill;              // EAGLE: globaltimer at the start of the fill kernel (= end of the draft replays)
    uint32_t gt[GCPU_MAX_GRAPHS]; // duration of each graph (ns): boot measurement, then a moving average
    uint32_t gt_dr[GCPU_MAX_GRAPHS];   // EAGLE: duration of one draft replay per draft bucket (ns), likewise
    float acc_all;                // running acceptance rate of all drafts (new requests start from it)
    float pos_t[MAX_DRAFT], pos_a[MAX_DRAFT];   // per draft position, all requests: tries and acceptances (decayed)
    uint32_t declined;            // steps in a row that declined to speculate although drafts were available
    uint32_t sel_last;            // the step switch's branch as last set (it keeps its value between iterations);
                                  // 0xFFFFFFFF: unknown (reset before every launch)
    uint64_t stat[GCPU_NSTAT];
    // hybrid prompt cache: pages the copy kernel copies this iteration (after sched, before the model step)
    uint32_t ncopy, nsave, cp_src[MAXCP], cp_dst[MAXCP];   // [0, nsave): saves (phase 1), then restores
    // checkpoints: the recurrent state after the first ck_h KV blocks of a prompt, keyed by that prefix's cache key
    uint32_t ck_valid[MAX_CK], ck_h[MAX_CK];
    uint64_t ck_key[MAX_CK], ck_used[MAX_CK], ck_clock, ck_saves, ck_hits;
};

// Tensor parallel: one model step as rank 0 chose it. Lives in rank 0's device memory; the other ranks read it over
// NVLink (CUDA IPC). The model-ABI arrays follow the header (see plan_layout).
struct GcpuPlan {
    uint64_t seq;                       // plans published so far; written last (release)
    uint32_t op, graph, size, rows, n, used, stop, nlog, nidx, pad;
    uint32_t nb[MAXB];                  // KV blocks of each real row (its block-table entries)
    int32_t qsl[MAXB + 1], seq_lens[MAXB];
    int64_t logits_idx[MAXLOG];         // [nidx]
    float lg_temp[MAXLOG];              // [nlog] sampling parameters of each logits row
    uint32_t lg_seed[MAXLOG], lg_step[MAXLOG], lg_on[MAXLOG], lg_top_kp[MAXLOG];
    uint32_t dbi, dk_run, dbs, pad2;    // EAGLE: draft bucket (index, size) and replays of this step
    int64_t d_ids[MAXB], d_pos[MAXB], d_lim[MAXB], d_gidx[MAXB];
    uint32_t row_d[MAXB];
    uint32_t row_slot[MAXB];            // hybrid: slot of each real row (its fixed groups' blocks: see fixed_block)
    uint32_t row_rot[MAXB];             // hybrid: the slot's state-block rotation
    uint32_t row_nacc[MAXB];            // hybrid + speculation: the slot's num_accepted
    int32_t ngram[MAXB * MAX_NGRAM];    // hybrid: each row's n-gram context (ngram_n tokens)
};
// Sampling results: every rank samples its own vocabulary columns of each logits row (SAMPLE_SPLIT parts) and
// writes the best (noisy) logit and token id here; rank 0 merges them. With tp > 1 this lives in rank 0's plan
// buffer and the other ranks write their parts over NVLink, then their done[] counter (= plan seq).
struct TpParts {
    float val[MAX_TP][MAXLOG * SAMPLE_SPLIT];
    uint32_t idx[MAX_TP][MAXLOG * SAMPLE_SPLIT];
    float tk_val[MAX_TP][MAXLOG * SAMPLE_SPLIT * GCPU_TOP_K_MAX];
    uint32_t tk_idx[MAX_TP][MAXLOG * SAMPLE_SPLIT * GCPU_TOP_K_MAX];
    float tk_max[MAX_TP][MAXLOG * SAMPLE_SPLIT];
    float tk_sum[MAX_TP][MAXLOG * SAMPLE_SPLIT];
    uint64_t done[MAX_TP];
};
struct PlanArrays { int64_t *ids, *pos, *slot; int32_t *bt; };
static inline size_t plan_hdr_bytes() { return (sizeof(GcpuPlan) + 255) / 256 * 256; }
static inline size_t plan_parts_off(const GcpuBoot &b) {
    return (plan_hdr_bytes() + 24ull * b.max_tokens + 4ull * b.max_rows * b.max_blocks_per_seq + 255) / 256 * 256;
}
static inline size_t plan_bytes(const GcpuBoot &b) { return plan_parts_off(b) + sizeof(TpParts); }
static inline PlanArrays plan_arrays(void *base, const GcpuBoot &b) {
    uint8_t *p = (uint8_t *)base + plan_hdr_bytes();
    PlanArrays a;
    a.ids = (int64_t *)p; a.pos = a.ids + b.max_tokens; a.slot = a.pos + b.max_tokens; a.bt = (int32_t *)(a.slot + b.max_tokens);
    return a;
}

// How the resident loop picks the step's graph. With an IF node per captured graph the loop pays for every one of them
// on every iteration (each is evaluated, and the scheduler sets each handle): about 1.8 us per graph on a B300, ~0.2 ms
// per step for the ~100 graphs of a hybrid model with MTP, more with the draft rounds' IF nodes. One SWITCH node
// (CUDA 12.8+) whose branch is the step's graph costs the same as a single IF node whatever the number of graphs.
// GCPU_GRAPH_SWITCH=0: the IF nodes.
struct GraphSel {
    uint32_t on;                                   // SWITCH nodes are in the graph
    uint32_t n;                                    // branches of the step switch (the non-draft graphs)
    uint32_t br[GCPU_MAX_GRAPHS];                  // graph -> branch (n: none)
    cudaGraphConditionalHandle h;                  // the step switch
    cudaGraphConditionalHandle dr[MAX_DRAFT];      // draft round j: branch = draft bucket
    uint32_t cu_n;                                 // branches of the catch-up switch (CATCHUP graphs)
    uint32_t cu_br[GCPU_MAX_GRAPHS];               // CATCHUP graph -> branch
    cudaGraphConditionalHandle cu_h;               // the catch-up switch (after sampling, before the scheduler)
};

struct Dev {
    GcpuBoot b;
    uint32_t tp;               // tensor-parallel ranks (1: single GPU)
    GcpuPlan *tplan;           // tp > 1: the plan published for the other ranks
    PlanArrays pl;
    TpParts *parts;            // sampling results of every rank (in the plan buffer when tp > 1)
    uint32_t spec_k, spec_nmin, spec_nmax;   // n-gram speculation (spec_k = 0: off)
    uint32_t tenant_scope;     // prefix cache per lane (GCPU_TENANT_ISOLATION=1)
    uint32_t n_ver, ver_size[GCPU_MAX_GRAPHS], ver_rows[GCPU_MAX_GRAPHS], ver_graph[GCPU_MAX_GRAPHS];
    uint32_t ver_cap[GCPU_MAX_GRAPHS], ver_rows_max;   // hybrid: drafts per row of each VERIFY graph (uniform)
    uint32_t spec_states;      // hybrid: state blocks per recurrent group per slot (1 + the adapter's spec_k)
    uint32_t spec_method, n_dr, dr_size[GCPU_MAX_GRAPHS], dr_graph[GCPU_MAX_GRAPHS];   // EAGLE draft graphs
    uint32_t hybrid;           // state-space hybrid model: PREFILL-graph steps alternate with decode steps
    uint32_t n_ck, ck_base;    // hybrid prompt cache: checkpoints; first reserved page (n_ck * nfg pages)
    uint32_t ck_tail;          // also checkpoint the end of every new prompt (GCPU_PROMPT_CACHE_TAIL=0: only `ckpt`)
    uint32_t ck_stride;        // and every ck_stride prompt tokens of a prefill (GCPU_PROMPT_CACHE_STRIDE, whole blocks; 0: off)
    uint32_t cu_after;         // MTP: CATCHUP graphs run after sampling (first drafts for every row, not only greedy ones)
    uint32_t cu_of[GCPU_MAX_GRAPHS];   // DECODE / VERIFY graph -> its CATCHUP graph (NONE32: none)
    uint32_t spec_force;       // GCPU_SPEC_DEPTH=k (experiments): hybrid VERIFY steps always draft k deep where rows have room
    uint32_t spec_req;         // scale the per-position rates by the request's own rate (GCPU_SPEC_REQ, default 1)
    float spec_win;            // tries a request's acceptance rate stands for (GCPU_SPEC_WINDOW, default 16); 0: the old
                               // estimate (the request's rate over ~6 tries, a^j at position j)
    uint32_t srpt;             // prefill order: least remaining prompt first (not overtaking a running prefill), aged by
                               // this many tokens per ms waited (GCPU_PREFILL_SRPT, e.g. 48); 0 (default): arrival order
    uint32_t *ck_blk;          // [n_ck, max_blocks_per_seq] the prefix KV blocks each checkpoint pins
    // PREFILL_FRESH / PREFILL_CONT graphs by (tokens per row, rows), sorted by (tokens, rows). pf_pad 0: every row
    // runs exactly pf_size tokens. pf_pad 1: up to pf_rows rows of 1..pf_size tokens each, packed; the rest of the
    // graph's tokens go to its pf_rows padding rows (null blocks, at most pf_size tokens each)
    uint32_t pf_pad;
    uint32_t kv_chunk;         // GCPU_KV_CHUNK (blocks; 0: off): KV a chunk at a time instead of the whole turn (see the
                               // extension pass in sched_kernel); not with tensor parallel yet
    uint32_t n_pf, pf_size[GCPU_MAX_GRAPHS], pf_rows[GCPU_MAX_GRAPHS], pf_graph[GCPU_MAX_GRAPHS];
    uint32_t n_pc, pc_size[GCPU_MAX_GRAPHS], pc_rows[GCPU_MAX_GRAPHS], pc_graph[GCPU_MAX_GRAPHS];
    cudaGraphConditionalHandle dr_h[MAX_DRAFT][GCPU_MAX_GRAPHS];   // replay j, draft bucket g
    GcpuCtrl *ctrl;
    const uint8_t *req_ring;   // lane c: req_ring + c * req_cap * req_rec_bytes
    GcpuTok *tok_ring;         // lane c: tok_ring + c * tok_cap
    uint32_t req_rec_bytes, lane_reserve;   // lane_reserve: token-ring room a lane needs to run or admit
    Slot *slots;
    uint32_t *hist;          // [nslots, max_model_len] token history
    uint32_t *slot_blocks;   // [nslots, max_blocks_per_seq]
    uint32_t *free_blocks;   // stack of free KV block ids (block 0 is the trash block, never handed out)
    State *st;
    // prefix cache (per KV block: refcount, allocation generation, hash-table index, parent, LRU position)
    uint32_t prefix_cache, ht_mask, lru_mask;
    uint32_t *bk_ref, *bk_gen, *bk_ht, *bk_parent, *bk_pgen, *bk_lru, *bk_tok;
    uint64_t *bk_key;
    uint64_t *ht_key;        // 0 empty, 1 tombstone, else a block's prefix key
    uint32_t *ht_val;
    uint32_t *lru;           // ring of evictable blocks in release order (stale entries are skipped)
    uint64_t *rpow;          // R^j mod p
    uint64_t *scr64;         // scratch: prefix hashes
    uint32_t *scr32;         // scratch: lookup candidates
    uint32_t n_dec, n_mx, mx_rows_max, plan;   // plan: graph durations known -> prefill batching by cost
    uint32_t dec_size[GCPU_MAX_GRAPHS], dec_graph[GCPU_MAX_GRAPHS];
    uint32_t mx_size[GCPU_MAX_GRAPHS], mx_rows[GCPU_MAX_GRAPHS], mx_graph[GCPU_MAX_GRAPHS];   // sorted by size
    cudaGraphConditionalHandle loop_h;
    cudaGraphConditionalHandle if_h[GCPU_MAX_GRAPHS];
    GraphSel sel;              // SWITCH nodes (one per step, one per draft round) instead of an IF node per graph
};

// ------------------------------------------------------------------------------------------------
// helpers
__host__ __device__ __forceinline__ uint32_t fmix32(uint32_t h) {
    h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13; h *= 0xc2b2ae35u; h ^= h >> 16;
    return h;
}
__host__ __device__ __forceinline__ uint32_t check_term(uint32_t w, uint32_t i) { return fmix32(w ^ (i * 0x9E3779B9u)); }
__device__ __forceinline__ uint64_t fmix64(uint64_t k) {
    k ^= k >> 33; k *= 0xff51afd7ed558ccdull; k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ull; k ^= k >> 33;
    return k;
}
__device__ __forceinline__ uint64_t addm(uint64_t a, uint64_t b) { const uint64_t s = a + b; return s >= MODP ? s - MODP : s; }
__host__ __device__ __forceinline__ uint64_t mulm(uint64_t a, uint64_t b) {   // a, b < p
#ifdef __CUDA_ARCH__
    const uint64_t lo = a * b, hi = __umul64hi(a, b);
#else
    const unsigned __int128 m = (unsigned __int128)a * b;
    const uint64_t lo = (uint64_t)m, hi = (uint64_t)(m >> 64);
#endif
    uint64_t r = (lo & MODP) + (lo >> 61) + (hi << 3);     // 2^61 = 1 and 2^64 = 8 (mod p)
    r = (r & MODP) + (r >> 61);
    return r >= MODP ? r - MODP : r;
}

__device__ __forceinline__ uint64_t ld_acquire_sys(const uint64_t *p) {
    return cuda::atomic_ref<uint64_t, cuda::thread_scope_system>(*const_cast<uint64_t *>(p)).load(cuda::memory_order_acquire);
}
__device__ __forceinline__ uint64_t ld_relaxed_sys(const uint64_t *p) {
    return cuda::atomic_ref<uint64_t, cuda::thread_scope_system>(*const_cast<uint64_t *>(p)).load(cuda::memory_order_relaxed);
}
__device__ __forceinline__ void st_release_sys(uint64_t *p, uint64_t v) {
    cuda::atomic_ref<uint64_t, cuda::thread_scope_system>(*p).store(v, cuda::memory_order_release);
}
__device__ __forceinline__ void st_relaxed_sys(uint64_t *p, uint64_t v) {
    cuda::atomic_ref<uint64_t, cuda::thread_scope_system>(*p).store(v, cuda::memory_order_relaxed);
}
__device__ __forceinline__ uint64_t globaltimer() {
    uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}
// The noise depends on (seed, position, token id) only, not on the request id: the same seed and prompt give the same
// reply (a client that wants different replies sends different seeds; the OpenAI front end picks one when none is given).
__device__ __forceinline__ float uniform01(uint32_t seed, uint32_t step, uint32_t i) {
    uint32_t h = fmix32(seed ^ fmix32(0x2545F491u ^ fmix32(step ^ fmix32(i + 0x9E3779B9u))));
    // open interval (0, 1). 23 bits, so that k + 0.5 is exact: with 24, the largest k rounded up to u = 1.0 and the
    // Gumbel noise -log(-log(u)) became +inf, which picked a random token once in 2^24 draws
    return ((float)(h >> 9) + 0.5f) * (1.0f / 8388608.0f);
}

// block-wide primitives (every thread of the scheduler block must call them)
__device__ uint32_t scan_bool(bool v, uint32_t *total) {   // exclusive rank of v among the threads; *total = count
    __shared__ uint32_t s_w[NWARPS];
    const uint32_t lane = threadIdx.x & 31, w = threadIdx.x >> 5, m = __ballot_sync(0xffffffffu, v);
    if (lane == 0) s_w[w] = __popc(m);
    __syncthreads();
    uint32_t off = 0, tot = 0;
    for (uint32_t i = 0; i < NWARPS; ++i) { off += i < w ? s_w[i] : 0; tot += s_w[i]; }
    __syncthreads();
    *total = tot;
    return off + __popc(m & ((1u << lane) - 1u));
}
__device__ uint32_t scan_u32(uint32_t v) {                  // inclusive prefix sum over the threads
    __shared__ uint32_t s_w[NWARPS];
    const uint32_t lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    for (uint32_t o = 1; o < 32; o <<= 1) {
        const uint32_t u = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += u;
    }
    if (lane == 31) s_w[w] = v;
    __syncthreads();
    uint32_t off = 0;
    for (uint32_t i = 0; i < w; ++i) off += s_w[i];
    __syncthreads();
    return v + off;
}
__device__ uint64_t scan_addm(uint64_t v) {                 // inclusive prefix sum mod p over the threads
    __shared__ uint64_t s_w[NWARPS];
    const uint32_t lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    for (uint32_t o = 1; o < 32; o <<= 1) {
        const uint64_t u = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v = addm(v, u);
    }
    if (lane == 31) s_w[w] = v;
    __syncthreads();
    uint64_t off = 0;
    for (uint32_t i = 0; i < w; ++i) off = addm(off, s_w[i]);
    __syncthreads();
    return addm(v, off);
}

// ------------------------------------------------------------------------------------------------
// sampling: SAMPLE_SPLIT blocks per logits row of the previous step, each the argmax of a vocab slice.
// Greedy: argmax of the logits (ties -> lowest id). Temperature T > 0: Gumbel-max over logits / T, which is
// an exact draw from softmax(logits / T); the noise depends only on (seed, request, position, token id).
__device__ __forceinline__ bool is_better(float v, uint32_t i, float bv, uint32_t bi) {
    return v > bv || (v == bv && i < bi);
}
__device__ __forceinline__ void better(float &bv, uint32_t &bi, float v, uint32_t i) {
    if (is_better(v, i, bv, bi)) { bv = v; bi = i; }
}
__device__ __forceinline__ bool top_kp_active(uint32_t top_kp) {
    const uint32_t tk = top_kp & 0xFFFFu, tp = top_kp >> 16;
    return tk > 0u || (tp > 0u && tp < 65535u);
}
// One block per (logits row j, split part): best noisy logit and its global token id over this rank's columns
// [voff, voff + width) of row j, written to parts[rank]. When top_kp is active and T > 0, collects exact
// per-slice top-K raw logits (K <= 64) + exact slice softmax denominator (tk_max, tk_sum) so sched_kernel
// performs exact top_k + top_p nucleus sampling over the global vocabulary across all splits and TP ranks.
__device__ void sample_block(const float *__restrict__ logits, uint32_t stride, uint32_t width, uint32_t voff,
                             uint32_t nlog, const float *temp, const uint32_t *seed,
                             const uint32_t *step, const uint32_t *on, const uint32_t *top_kp_arr,
                             TpParts *parts, uint32_t rank, bool remote) {
    const uint32_t j = blockIdx.x / SAMPLE_SPLIT, part = blockIdx.x % SAMPLE_SPLIT;
    if (j >= nlog || !on[j]) return;
    const float *row = logits + (size_t)j * stride;
    const float T = temp[j];
    const uint32_t sd = seed[j], st = step[j], tkp = top_kp_arr[j];
    const uint32_t chunk = (width + SAMPLE_SPLIT - 1) / SAMPLE_SPLIT, c0 = part * chunk, c1 = min(width, c0 + chunk);

    if (T > 0.f && top_kp_active(tkp)) {
        const uint32_t tk_raw = tkp & 0xFFFFu;
        const uint32_t K = (tk_raw > 0u && tk_raw < GCPU_TOP_K_MAX) ? tk_raw : GCPU_TOP_K_MAX;
        // Pass 1: exact slice max logit for numerically stable full-vocab softmax, and each thread's best (value, id)
        float tmax = -INFINITY; uint32_t timax = 0xFFFFFFFFu;
        for (uint32_t i = c0 + threadIdx.x; i < c1; i += SAMPLE_THREADS) {
            float v = row[i];
            if (is_better(v, voff + i, tmax, timax)) { tmax = v; timax = voff + i; }
        }
        __shared__ float s_tv[SAMPLE_THREADS];
        __shared__ uint32_t s_ti[SAMPLE_THREADS];
        s_tv[threadIdx.x] = tmax; s_ti[threadIdx.x] = timax;
        float wmax = tmax;
        for (int o = 16; o; o >>= 1) {
            float u = __shfl_down_sync(0xffffffffu, wmax, o);
            if (u > wmax) wmax = u;
        }
        __shared__ float s_red[SAMPLE_THREADS / 32];
        __shared__ float s_bmax;
        if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = wmax;
        __shared__ float s_v[GCPU_TOP_K_MAX], s_cv[512], s_cut;
        __shared__ uint32_t s_i[GCPU_TOP_K_MAX], s_ci[512], s_cut_i, s_nc;
        if (threadIdx.x < GCPU_TOP_K_MAX) { s_v[threadIdx.x] = -INFINITY; s_i[threadIdx.x] = 0xFFFFFFFFu; }
        if (threadIdx.x == 0) { s_cut = -INFINITY; s_cut_i = 0xFFFFFFFFu; s_nc = 0u; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float m = s_red[0];
            for (int w = 1; w < SAMPLE_THREADS / 32; ++w) if (s_red[w] > m) m = s_red[w];
            s_bmax = m;
        }
        // The K-th best of the threads' bests: the slice holds at least K elements as good (those K), so its top K are
        // all at least as good; elements below it are never kept. (One pass with a cutoff that rose as candidates were
        // insertion-sorted by one thread took 60 rounds of two barriers per slice.)
        {
            uint32_t rank = 0;
            if (timax != 0xFFFFFFFFu)
                for (uint32_t u = 0; u < SAMPLE_THREADS; ++u) rank += s_ti[u] != 0xFFFFFFFFu && is_better(s_tv[u], s_ti[u], tmax, timax);
            if (timax != 0xFFFFFFFFu && rank == K - 1) { s_cut = tmax; s_cut_i = timax; }
        }
        __syncthreads();
        const float bmax = s_bmax, cut = s_cut;
        const uint32_t cut_i = s_cut_i;
        const float invT = 1.0f / T;
        float lsum = 0.0f;
        // Pass 2: exact slice sum_exp, and every element at least as good as the cutoff
        for (uint32_t base = c0; base < c1; base += SAMPLE_THREADS) {
            const uint32_t i = base + threadIdx.x;
            if (i < c1) {
                const float v = row[i];
                if (bmax > -INFINITY) lsum += expf((v - bmax) * invT);
                if (!is_better(cut, cut_i, v, voff + i)) {
                    const uint32_t pos = atomicAdd(&s_nc, 1u);
                    if (pos < 512u) { s_cv[pos] = v; s_ci[pos] = voff + i; }
                }
            }
        }
        __syncthreads();
        const uint32_t nc = s_nc;
        if (nc <= 512u) {                                      // top K of the candidates by rank (ids are distinct)
            for (uint32_t q = threadIdx.x; q < nc; q += SAMPLE_THREADS) {
                uint32_t rank = 0;
                for (uint32_t u = 0; u < nc; ++u) rank += is_better(s_cv[u], s_ci[u], s_cv[q], s_ci[q]);
                if (rank < K) { s_v[rank] = s_cv[q]; s_i[rank] = s_ci[q]; }
            }
            __syncthreads();
        } else {
            // more than 512 elements at least as good as the cutoff (adversarial logits): the slice again, insertion
            // into the top K by one thread, the cutoff rising as it fills
            if (threadIdx.x == 0) { s_cut = -INFINITY; s_cut_i = 0xFFFFFFFFu; s_nc = 0u; }
            __syncthreads();
            for (uint32_t base = c0; base < c1; base += SAMPLE_THREADS) {
                const uint32_t i = base + threadIdx.x;
                if (i < c1) {
                    const float v = row[i];
                    if (is_better(v, voff + i, s_cut, s_cut_i)) {
                        const uint32_t pos = atomicAdd(&s_nc, 1u);
                        if (pos < 512u) { s_cv[pos] = v; s_ci[pos] = voff + i; }
                    }
                }
                __syncthreads();
                const bool flush = s_nc >= 256u || base + SAMPLE_THREADS >= c1;
                __syncthreads();
                if (flush) {
                    if (threadIdx.x == 0) {
                        const uint32_t n2 = min(s_nc, 512u);
                        for (uint32_t q = 0; q < n2; ++q) {
                            const float cv = s_cv[q]; const uint32_t ci = s_ci[q];
                            if (!is_better(cv, ci, s_v[K - 1], s_i[K - 1])) continue;
                            uint32_t pos = K - 1;
                            while (pos > 0 && is_better(cv, ci, s_v[pos - 1], s_i[pos - 1])) {
                                s_v[pos] = s_v[pos - 1]; s_i[pos] = s_i[pos - 1];
                                --pos;
                            }
                            s_v[pos] = cv; s_i[pos] = ci;
                        }
                        s_cut = s_v[K - 1]; s_cut_i = s_i[K - 1]; s_nc = 0u;
                    }
                    __syncthreads();
                }
            }
        }
        // Reduce slice sum_exp
        for (int o = 16; o; o >>= 1) lsum += __shfl_down_sync(0xffffffffu, lsum, o);
        if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = lsum;
        __syncthreads();
        const size_t base_out = (size_t)blockIdx.x * GCPU_TOP_K_MAX;
        if (threadIdx.x < GCPU_TOP_K_MAX) {
            parts->tk_val[rank][base_out + threadIdx.x] = threadIdx.x < K ? s_v[threadIdx.x] : -INFINITY;
            parts->tk_idx[rank][base_out + threadIdx.x] = threadIdx.x < K ? s_i[threadIdx.x] : 0xFFFFFFFFu;
        }
        if (threadIdx.x == 0) {
            float bsum = 0.0f;
            for (int w = 0; w < SAMPLE_THREADS / 32; ++w) bsum += s_red[w];
            parts->tk_max[rank][blockIdx.x] = bmax;
            parts->tk_sum[rank][blockIdx.x] = bsum;
        }
        __syncthreads();
        if (remote && threadIdx.x == 0) __threadfence_system();
        return;
    }

    float best = -INFINITY; uint32_t bi = 0xFFFFFFFFu;
    auto visit = [&](uint32_t i, float x) {
        if (T > 0.f) x = x / T - logf(-logf(uniform01(sd, st, voff + i)));   // Gumbel-max == exact sampling
        better(best, bi, x, voff + i);
    };
    // 16-byte loads over the aligned middle of the slice, four in flight per thread; single floats before and after.
    // The pick is the same in any order (the larger value, then the smaller id), so the token is too.
    uint32_t head = (uint32_t)((16u - ((uintptr_t)(row + c0) & 15u)) & 15u) / 4u;
    if (((uintptr_t)row & 3u) || head > c1 - c0) head = c1 - c0;   // (rows not even float-aligned: all single)
    const uint32_t a0 = c0 + head, n4 = (c1 - a0) / 4u, a1 = a0 + 4u * n4;
    for (uint32_t i = c0 + threadIdx.x; i < a0; i += SAMPLE_THREADS) visit(i, row[i]);
    for (uint32_t i = a1 + threadIdx.x; i < c1; i += SAMPLE_THREADS) visit(i, row[i]);
    const float4 *r4 = (const float4 *)(row + a0);
    for (uint32_t base = threadIdx.x; base < n4; base += SAMPLE_THREADS * 4) {
        float4 v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) { const uint32_t q = base + k * SAMPLE_THREADS; if (q < n4) v[k] = r4[q]; }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t q = base + k * SAMPLE_THREADS;
            if (q >= n4) continue;
            const uint32_t i = a0 + 4u * q;
            visit(i, v[k].x); visit(i + 1, v[k].y); visit(i + 2, v[k].z); visit(i + 3, v[k].w);
        }
    }
    for (int o = 16; o; o >>= 1) better(best, bi, __shfl_down_sync(0xffffffffu, best, o), __shfl_down_sync(0xffffffffu, bi, o));
    __shared__ float sb[SAMPLE_THREADS / 32]; __shared__ uint32_t si[SAMPLE_THREADS / 32];
    if ((threadIdx.x & 31) == 0) { sb[threadIdx.x >> 5] = best; si[threadIdx.x >> 5] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < SAMPLE_THREADS / 32; ++w) better(best, bi, sb[w], si[w]);
        parts->val[rank][blockIdx.x] = best; parts->idx[rank][blockIdx.x] = bi;
        if (remote) __threadfence_system();   // rank 0 reads it over NVLink after this rank's done[] release
    }
}

__global__ void __launch_bounds__(SAMPLE_THREADS) sample_kernel(const Dev *__restrict__ D) {
    State *S = D->st;
    if (S->op != OP_NONE && blockIdx.x == 0 && threadIdx.x == 0) S->t_sample = globaltimer();
    if (S->op == OP_NONE) return;
    sample_block(D->b.logits, D->b.logits_stride, D->b.vocab, D->b.vocab_offset, S->nlog, S->lg_temp, S->lg_seed,
                 S->lg_step, S->lg_on, S->lg_top_kp, D->parts, 0u, false);
}

// ------------------------------------------------------------------------------------------------
// token ring
__device__ void write_tok(const Dev *D, uint32_t lane, uint64_t i, uint64_t req_id, uint32_t index, uint32_t token,
                          uint32_t flags) {
    GcpuTok *t = &D->tok_ring[(size_t)lane * D->b.tok_cap + i % D->b.tok_cap];
    t->req_id = req_id; t->index = index; t->token = token; t->flags = flags;
    uint32_t w[5] = {(uint32_t)i, (uint32_t)req_id, index, token, flags}, s = 0;
    for (uint32_t k = 0; k < 5; ++k) s += check_term(w[k], k);
    t->check = fmix32(s);
    t->seq = i;
}
__device__ void publish(const Dev *D, State *S, uint32_t lane, uint64_t req_id, uint32_t index, uint32_t token,
                        uint32_t flags) {
    write_tok(D, lane, S->tok_tail[lane]++, req_id, index, token, flags);   // thread 0 only
}
__device__ __forceinline__ void stat_add(State *S, int k, uint64_t v) {
    atomicAdd((unsigned long long *)&S->stat[k], (unsigned long long)v);
}
// Scheduling order: priority (high first), then deadline slack (earliest first), then arrival order.
__device__ __forceinline__ uint64_t sched_key(const Slot &sl, uint64_t now) {
    uint64_t slack = 0xFFFFFFull;
    if (sl.deadline) slack = sl.deadline > now ? min((unsigned long long)((sl.deadline - now) >> 16), 0xFFFFFEull) : 0ull;   // 65.5 us units
    return ((uint64_t)(255u - min(sl.priority, 255u)) << 56) | (slack << 32) | sl.order;
}

// KV a step may write past a row's history: its last token and up to spec_k drafts
__device__ __forceinline__ uint32_t step_room(const Dev *D) {
    return 1u + min(max(D->spec_k, D->b.spec_k), (uint32_t)MAX_DRAFT);
}
// Blocks slot s needs for the rest of its turn (its history plus the tokens it may still generate), at most a sequence
__device__ __forceinline__ uint32_t turn_blocks(const Dev *D, const Slot &sl) {
    const uint32_t BS = D->b.block_size, rem = sl.max_new > sl.gen ? sl.max_new - sl.gen : 0u;
    return min((sl.len + rem + step_room(D) - 1 + BS - 1) / BS, D->b.max_blocks_per_seq);
}
// With GCPU_KV_CHUNK: what slot s holds for now (its history, the next step and one chunk), at most its turn
__device__ __forceinline__ uint32_t chunk_blocks(const Dev *D, const Slot &sl) {
    const uint32_t BS = D->b.block_size;
    return min(turn_blocks(D, sl), (sl.len + step_room(D) + BS - 1) / BS + D->kv_chunk);
}

// Prefill rows with GCPU_PREFILL_SRPT set (off by default): priority, then deadline, then a prefill already running,
// then the least remaining prompt, then arrival. AgentX replays on B300 (Qwen4, 8 sessions): first token p90 262 ms vs
// 281 ms in arrival order, but p99 862 vs 827 ms, as the slowest first tokens are long first turns. Arrival order is the
// default. A short turn (a tool result resuming from the prompt cache) no longer waits behind another request's long
// prefill that has not started (60k tokens take ~1 s on a B300), but a running prefill is never overtaken: the long
// first turns of sessions are the slowest first tokens, and letting short turns cut in made them slower still. Every
// millisecond a request has waited counts as D->srpt tokens done, so a long prompt is not passed for long either.
__device__ __forceinline__ uint64_t prefill_key(const Dev *D, const Slot &sl, uint64_t now) {
    const uint64_t k = sched_key(sl, now);
    if (!D->srpt) return k;
    const uint64_t waited_ms = now > sl.t_ready ? (now - sl.t_ready) / 1000000ull : 0ull;
    const uint64_t rem = sl.len > sl.kv ? sl.len - sl.kv : 0ull, age = waited_ms * D->srpt;
    const uint64_t eff = sl.begun ? 0ull : rem > age ? rem - age : 0ull;
    return (k & ~0xFFFFFFFFull) | (min(eff, (uint64_t)0x1FFFF) << 15) | (sl.order & 0x7FFFu);
}

// ------------------------------------------------------------------------------------------------
// prefix cache and KV blocks. Block i of a history covers positions [i*BS, (i+1)*BS). Its prefix hash is
// P_i = sum_{j < (i+1)*BS} (t_j + 1) * R^j mod p; its table key mixes P_i with i.
__device__ __forceinline__ uint64_t cache_key(uint64_t P, uint32_t i, uint64_t scope = 0) {
    const uint64_t k = fmix64(P ^ (0x9E3779B97F4A7C15ull * (uint64_t)(i + 1)) ^ scope);
    return k < 2 ? k + 2 : k;
}
// --tenant-isolation: cached blocks are found only by requests of the client that computed them (its lane, while it
// holds the lane: no cross-tenant prefix sharing, so no timing side channel on other tenants' prompts); agents of one
// agentd still share theirs.
__device__ __forceinline__ uint64_t tenant_scope(const Dev *D, const Slot &sl) {
    // one scope per client, not per lane: the lane's next client must not hit the last one's prefixes
    return D->tenant_scope ? 0xD6E8FEB86659FD93ull * ((uint64_t)sl.epoch * GCPU_MAX_CLIENTS + sl.owner + 1) : 0ull;
}
__device__ uint64_t block_hash(const Dev *D, const uint32_t *row, uint32_t i) {   // block i's term of P
    const uint32_t BS = D->b.block_size, j0 = i * BS;
    uint64_t c = 0;
    for (uint32_t j = j0; j < j0 + BS; ++j) c = addm(c, mulm((uint64_t)row[j] + 1, D->rpow[j]));
    return c;
}
// the same term, and the block's tokens copied to dst (its bk_tok row): the publishing pass does both in parallel
__device__ uint64_t block_hash_copy(const Dev *D, const uint32_t *row, uint32_t i, uint32_t *dst) {
    const uint32_t BS = D->b.block_size, j0 = i * BS;
    uint64_t c = 0;
    for (uint32_t j = 0; j < BS; ++j) {
        const uint32_t t = row[j0 + j];
        dst[j] = t;
        c = addm(c, mulm((uint64_t)t + 1, D->rpow[j0 + j]));
    }
    return c;
}
__device__ __forceinline__ void prefetch_l2(const void *p) { asm volatile("prefetch.global.L2 [%0];" :: "l"(p)); }
__device__ uint32_t ht_find(const Dev *D, uint64_t key) {   // table index holding key, or NONE32
    uint32_t h = (uint32_t)key & D->ht_mask;
    for (;;) {
        const uint64_t k = D->ht_key[h];
        if (k == key) return h;
        if (k == HT_EMPTY) return NONE32;
        h = (h + 1) & D->ht_mask;
    }
}
__device__ bool block_tokens_equal(const Dev *D, uint32_t c, const uint32_t *row, uint32_t i) {
    const uint32_t BS = D->b.block_size, *a = D->bk_tok + (size_t)c * BS, *t = row + (size_t)i * BS;
    for (uint32_t j = 0; j < BS; ++j) if (a[j] != t[j]) return false;
    return true;
}

// Unpin every KV block of slot s. A cached block nobody holds any more becomes evictable (pushed to the LRU
// ring, the request's deepest blocks first, so they are evicted before its prefix); other blocks go back to
// the free stack. The slot keeps its token history. All threads.
__device__ void release_blocks(const Dev *D, State *S, uint32_t s) {
    __shared__ uint32_t s_rb;
    Slot &sl = D->slots[s];
    const uint32_t nb = sl.nblocks;
    __syncthreads();
    if (threadIdx.x == 0) { s_rb = S->lru_tail; if (D->prefix_cache) S->lru_tail += nb; }
    __syncthreads();
    const uint32_t *blk = D->slot_blocks + (size_t)s * D->b.max_blocks_per_seq;
    for (uint32_t k = threadIdx.x; k < nb; k += blockDim.x) {
        const uint32_t b = blk[k], pos = s_rb + (nb - 1 - k);
        uint32_t entry = NONE32;
        if (atomicSub(&D->bk_ref[b], 1u) == 1u) {
            if (D->bk_ht[b] != NONE32) { entry = b; D->bk_lru[b] = pos; atomicAdd(&S->n_evictable, 1u); }
            else D->free_blocks[atomicAdd(&S->kv_top, 1u)] = b;
        }
        if (D->prefix_cache) D->lru[pos & D->lru_mask] = entry;
    }
    __syncthreads();
    if (threadIdx.x == 0) { sl.nblocks = 0; sl.kv = 0; sl.cached = 0; sl.pfx = 0; }
    __syncthreads();
}

// Move up to `want` evictable cached blocks, least recently released first, to the free stack. All threads.
__device__ void evict(const Dev *D, State *S, uint32_t want) {
    __shared__ uint32_t s_got;
    if (threadIdx.x == 0) s_got = 0;
    __syncthreads();
    for (;;) {
        const uint32_t head = S->lru_head, tail = S->lru_tail, got = s_got;
        __syncthreads();
        if (got >= want || head == tail) break;
        const uint32_t w = min(tail - head, (uint32_t)SCHED_THREADS), pos = head + threadIdx.x;
        uint32_t b = NONE32;
        if (threadIdx.x < w) {
            b = D->lru[pos & D->lru_mask];
            if (b != NONE32 && D->bk_lru[b] != pos) b = NONE32;        // stale: re-used or re-released since
        }
        uint32_t total;
        const uint32_t rank = scan_bool(b != NONE32, &total), need = want - got;
        if (b != NONE32 && rank < need) {
            const uint32_t h = D->bk_ht[b];
            if (h != NONE32) {
                D->ht_key[h] = HT_TOMB; D->bk_ht[b] = NONE32;
                atomicAdd(&S->ht_tombs, 1u); atomicSub(&S->ht_live, 1u);
            }
            D->bk_lru[b] = NONE32;
            D->free_blocks[atomicAdd(&S->kv_top, 1u)] = b;
            if (rank == need - 1) S->lru_head = pos + 1;                 // later entries stay queued
        }
        if (threadIdx.x == 0) {
            const uint32_t n = min(total, need);
            if (total < need) S->lru_head = head + w;
            s_got = got + n; S->n_evictable -= n;
            stat_add(S, GCPU_STAT_CACHE_EVICTIONS, n);
        }
        __syncthreads();
    }
    __syncthreads();
}

// Append `need` fresh blocks to slot s's list, evicting cached blocks when the free stack is short. The caller
// has checked kv_top + n_evictable >= need. All threads.
// hybrid: block of slot s, fixed group g, column c (column 0: the current state; with speculation, column i holds
// the state after the i-th token of a VERIFY row)
__device__ __forceinline__ uint32_t fixed_block(const GcpuBoot &b, uint32_t s, uint32_t rot, uint32_t g, uint32_t c) {
    const uint32_t n = b.fg_nblk[g];
    return 1u + s * b.fg_spb + b.fg_off[g] + (n > 1 ? (rot + c) % n : 0u);
}

// ---- hybrid prompt cache --------------------------------------------------------------------------------------
// A recurrent state cannot be rebuilt from cached KV blocks, so a hybrid prefix hit needs the state at the end of
// the hit: a checkpoint. A SUBMIT names a checkpoint position (ckpt, e.g. its shared system + tools prefix); its
// prefill is cut there, and after that chunk the slot's state pages (column 0 of every fixed group) are copied to a
// checkpoint's reserved pages, which also pins the prefix's KV blocks. A later request whose prompt starts with the
// same blocks takes them (as any prefix hit), gets the state copied into its own state pages, and continues the
// prefill from there. Copies run in copy_kernel, between sched and the model step of the same iteration.

// prompt tokens the next prefill chunk may take: up to the checkpoint first, if one is pending
__device__ __forceinline__ uint32_t ck_rem(const Slot &o, uint32_t stride) {
    uint32_t e = o.len;
    if (o.ckpt > o.kv && o.ckpt < e) e = o.ckpt;
    if (o.ckpt2 > o.kv && o.ckpt2 < e) e = o.ckpt2;
    if (stride && o.gen == 0) {                        // the next stride point of the prompt
        const uint32_t n = (o.kv / stride + 1) * stride;
        if (n < e) e = n;
    }
    return e - o.kv;
}
__device__ __forceinline__ uint32_t ck_page(const Dev *D, uint32_t v, uint32_t g) { return D->ck_base + v * D->b.nfg + g; }

// Drop checkpoint v: unpin its prefix blocks (cached ones become evictable). Thread 0.
__device__ void ck_unpin(const Dev *D, State *S, uint32_t v) {
    const uint32_t MB = D->b.max_blocks_per_seq;
    for (uint32_t i = 0; i < S->ck_h[v]; ++i) {
        const uint32_t b = D->ck_blk[(size_t)v * MB + i];
        if (atomicSub(&D->bk_ref[b], 1u) == 1u) {
            if (D->bk_ht[b] != NONE32) {
                const uint32_t pos = S->lru_tail++;
                D->bk_lru[b] = pos; D->lru[pos & D->lru_mask] = b; S->n_evictable++;
            } else D->free_blocks[S->kv_top++] = b;
        }
    }
    S->ck_valid[v] = 0; S->ck_h[v] = 0;
}

// Slot s has just computed exactly a checkpoint prefix of `at` tokens (kv == at, all its blocks published): save its
// state. Thread 0.
__device__ void ck_save(const Dev *D, State *S, uint32_t s, uint32_t at) {
    const Slot &sl = D->slots[s];
    const uint32_t BS = D->b.block_size, MB = D->b.max_blocks_per_seq, h = at / BS, nfg = D->b.nfg;
    if (h == 0 || sl.cached != h) return;
    const uint64_t key = cache_key(sl.pfx, h - 1, tenant_scope(D, sl));
    for (uint32_t v = 0; v < D->n_ck; ++v)
        if (S->ck_valid[v] && S->ck_key[v] == key && S->ck_h[v] == h) { S->ck_used[v] = ++S->ck_clock; return; }
    if (S->ncopy + nfg > MAXCP) return;
    uint32_t v = 0;
    for (uint32_t u = 0; u < D->n_ck; ++u) {             // a free checkpoint, else the least recently used
        if (!S->ck_valid[u]) { v = u; break; }
        if (S->ck_used[u] < S->ck_used[v]) v = u;
    }
    if (S->ck_valid[v]) ck_unpin(D, S, v);
    const uint32_t *blk = D->slot_blocks + (size_t)s * MB;
    for (uint32_t i = 0; i < h; ++i) {                     // the slot holds them: ref >= 1, not in the LRU
        D->ck_blk[(size_t)v * MB + i] = blk[i];
        atomicAdd(&D->bk_ref[blk[i]], 1u);
    }
    for (uint32_t g = 0; g < nfg; ++g) {
        S->cp_src[S->ncopy] = fixed_block(D->b, s, sl.rot, g, 0);
        S->cp_dst[S->ncopy] = ck_page(D, v, g);
        S->ncopy++;
    }
    S->ck_key[v] = key; S->ck_h[v] = h; S->ck_used[v] = ++S->ck_clock; S->ck_valid[v] = 1;
    S->ck_saves++;
}

// Admission of slot s with a prefix hit of `hit` blocks (D->scr64 holds the prefix hashes from lookup): the longest
// checkpointed prefix within the hit; its state is queued to be copied into the slot's state pages (rotation 0).
// Returns the blocks to take (0: none). All threads.
__device__ uint32_t ck_match(const Dev *D, State *S, uint32_t s, uint32_t hit, uint64_t *pfx) {
    __shared__ uint32_t s_h;
    __shared__ unsigned long long s_p;
    if (threadIdx.x == 0) {
        const Slot &sl = D->slots[s];
        const uint32_t nfg = D->b.nfg;
        const uint64_t scope = tenant_scope(D, sl);
        int best = -1;
        for (uint32_t v = 0; v < D->n_ck; ++v) {
            const uint32_t h = S->ck_h[v];
            if (!S->ck_valid[v] || h == 0 || h > hit) continue;
            if (S->ck_key[v] != cache_key(D->scr64[h - 1], h - 1, scope)) continue;
            if (best < 0 || h > S->ck_h[best]) best = (int)v;
        }
        s_h = 0; s_p = 0;
        if (best >= 0 && S->ncopy + nfg <= MAXCP) {
            const uint32_t v = (uint32_t)best;
            for (uint32_t g = 0; g < nfg; ++g) {
                S->cp_src[S->ncopy] = ck_page(D, v, g);
                S->cp_dst[S->ncopy] = fixed_block(D->b, s, 0u, g, 0);
                S->ncopy++;
            }
            S->ck_used[v] = ++S->ck_clock; S->ck_hits++;
            s_h = S->ck_h[v]; s_p = D->scr64[s_h - 1];
        }
    }
    __syncthreads();
    const uint32_t h = s_h;
    *pfx = s_p;
    __syncthreads();
    return h;
}

// Copy the pages sched queued before the model step reads them: phase 0 the checkpoint saves, then (a second graph
// node) phase 1 the restores, so a restore may read a checkpoint saved in the same iteration, or overwrite the state
// pages of a slot whose state was just saved.
__global__ void __launch_bounds__(256) copy_kernel(const Dev *__restrict__ D, uint32_t phase) {
    const State *S = D->st;
    const uint32_t c0 = phase ? S->nsave : 0u, n = (phase ? S->ncopy : S->nsave) - c0;
    if (n == 0) return;
    const uint64_t words = D->b.kv_page_bytes / 16, total = (uint64_t)n * words;
    uint4 *pool = (uint4 *)D->b.kv_pool;
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (uint64_t)gridDim.x * blockDim.x) {
        const uint32_t c = c0 + (uint32_t)(i / words);
        const uint64_t w = i - (uint64_t)(c - c0) * words;
        pool[(uint64_t)S->cp_dst[c] * words + w] = pool[(uint64_t)S->cp_src[c] * words + w];
    }
}

__device__ void alloc_blocks(const Dev *D, State *S, uint32_t s, uint32_t need) {
    const uint32_t top0 = S->kv_top;
    __syncthreads();
    if (top0 < need) evict(D, S, need - top0);
    Slot &sl = D->slots[s];
    const uint32_t nb = sl.nblocks, top = S->kv_top;
    __syncthreads();
    uint32_t *blk = D->slot_blocks + (size_t)s * D->b.max_blocks_per_seq;
    for (uint32_t k = threadIdx.x; k < need; k += blockDim.x) {
        const uint32_t b = D->free_blocks[top - 1 - k];
        blk[nb + k] = b;
        D->bk_ref[b] = 1; D->bk_gen[b]++; D->bk_ht[b] = NONE32; D->bk_lru[b] = NONE32;
    }
    __syncthreads();
    if (threadIdx.x == 0) { S->kv_top = top - need; sl.nblocks = nb + need; }
    __syncthreads();
}

// Longest cached prefix of slot s's history in whole blocks, leaving at least one token to compute (its logits
// are needed). Returns the number of blocks found; D->scr32[i] = cached block of block i, *pfx = prefix hash
// through the last block found. All threads.
__device__ uint32_t lookup(const Dev *D, uint32_t s, uint64_t *pfx) {
    __shared__ uint64_t s_carry;
    __shared__ uint32_t s_hit;
    const uint32_t BS = D->b.block_size, tid = threadIdx.x;
    const Slot &sl = D->slots[s];
    const uint32_t nb = min((sl.len - 1) / BS, D->b.max_blocks_per_seq);
    const uint32_t *row = D->hist + (size_t)s * D->b.max_model_len;
    for (uint32_t i = tid; i < nb; i += blockDim.x) D->scr64[i] = block_hash(D, row, i);
    if (tid == 0) { s_carry = 0; s_hit = nb; }
    __syncthreads();
    for (uint32_t base = 0; base < nb; base += blockDim.x) {          // P_i = prefix sums of the block terms
        const uint32_t i = base + tid;
        const uint64_t v = addm(scan_addm(i < nb ? D->scr64[i] : 0), s_carry);
        if (i < nb) D->scr64[i] = v;
        __syncthreads();
        if (tid == blockDim.x - 1) s_carry = v;
        __syncthreads();
    }
    for (uint32_t i = tid; i < nb; i += blockDim.x) {
        uint32_t c = NONE32;
        const uint32_t h = ht_find(D, cache_key(D->scr64[i], i, tenant_scope(D, sl)));
        if (h != NONE32) { c = D->ht_val[h]; if (!block_tokens_equal(D, c, row, i)) c = NONE32; }
        D->scr32[i] = c;
    }
    __syncthreads();
    for (uint32_t i = tid; i < nb; i += blockDim.x) {                 // exact chain: parent and its generation
        const uint32_t c = D->scr32[i];
        bool ok = c != NONE32;
        if (ok && i == 0) ok = D->bk_parent[c] == NONE32;
        else if (ok) {
            const uint32_t p = D->scr32[i - 1];
            ok = p != NONE32 && D->bk_parent[c] == p && D->bk_pgen[c] == D->bk_gen[p];
        }
        if (!ok) atomicMin(&s_hit, i);
    }
    __syncthreads();
    const uint32_t hit = s_hit;
    *pfx = hit ? D->scr64[hit - 1] : 0;
    __syncthreads();
    return hit;
}

// Publish block i of slot s (full, KV computed, its tokens already in bk_tok) under its table key
// (cache_key(P, i, scope)). If an identical block (same tokens, same parent) is already cached, the slot switches to
// it and frees its own copy. Thread 0 only. The table counters and stats go to n, added to S once per pass.
struct PubCount { uint32_t ins, dedup, live, tombs; };
__device__ __forceinline__ void insert_block(const Dev *D, State *S, uint32_t s, uint32_t i, uint64_t key, PubCount &n) {
    uint32_t *blk = D->slot_blocks + (size_t)s * D->b.max_blocks_per_seq;
    const uint32_t *row = D->hist + (size_t)s * D->b.max_model_len;
    const uint32_t b = blk[i], parent = i ? blk[i - 1] : NONE32, pgen = i ? D->bk_gen[parent] : 0u;
    uint32_t h = (uint32_t)key & D->ht_mask, tomb = NONE32;
    uint64_t k;
    while ((k = D->ht_key[h]) != key && k != HT_EMPTY) {
        if (k == HT_TOMB && tomb == NONE32) tomb = h;
        h = (h + 1) & D->ht_mask;
    }
    if (k == key) {
        const uint32_t c = D->ht_val[h];
        if (D->bk_parent[c] == parent && D->bk_pgen[c] == pgen && block_tokens_equal(D, c, row, i)) {
            if (D->bk_ref[c]++ == 0) { D->bk_lru[c] = NONE32; S->n_evictable--; }   // share the cached copy
            blk[i] = c;
            D->bk_ref[b] = 0; D->free_blocks[S->kv_top++] = b;
            n.dedup++;
            return;
        }
        D->bk_ht[c] = NONE32;      // stale entry (orphaned by an eviction, or a key collision): take it over
    } else {
        if (tomb != NONE32) { h = tomb; n.tombs++; }
        D->ht_key[h] = key; n.live++;
    }
    D->ht_val[h] = b; D->bk_ht[b] = h; D->bk_key[b] = key; D->bk_parent[b] = parent; D->bk_pgen[b] = pgen;
    n.ins++;
}

// Rare upkeep: rebuild the hash table when tombstones pile up; compact the LRU ring when stale entries pile up.
__device__ void cache_upkeep(const Dev *D, State *S) {
    const uint32_t tid = threadIdx.x;
    if (S->ht_tombs > (D->ht_mask + 1) / 4) {
        for (uint32_t h = tid; h <= D->ht_mask; h += blockDim.x) D->ht_key[h] = HT_EMPTY;
        __syncthreads();
        for (uint32_t b = tid; b < D->b.nblocks; b += blockDim.x) {
            if (D->bk_ht[b] == NONE32) continue;
            const uint64_t key = D->bk_key[b];
            uint32_t h = (uint32_t)key & D->ht_mask;
            while (atomicCAS((unsigned long long *)&D->ht_key[h], HT_EMPTY, key) != HT_EMPTY) h = (h + 1) & D->ht_mask;
            D->ht_val[h] = b; D->bk_ht[b] = h;
        }
        __syncthreads();
        if (tid == 0) S->ht_tombs = 0;
        __syncthreads();
    }
    const uint32_t head = S->lru_head, n = S->lru_tail - head;
    if (n > (D->lru_mask + 1) / 2) {
        __shared__ uint32_t s_out;
        if (tid == 0) s_out = head;
        __syncthreads();
        for (uint32_t off = 0; off < n; off += blockDim.x) {
            const uint32_t pos = head + off + tid;
            uint32_t b = off + tid < n ? D->lru[pos & D->lru_mask] : NONE32;
            if (b != NONE32 && D->bk_lru[b] != pos) b = NONE32;
            uint32_t total;
            const uint32_t rank = scan_bool(b != NONE32, &total), out = s_out;   // reads done before the writes
            if (b != NONE32) { D->lru[(out + rank) & D->lru_mask] = b; D->bk_lru[b] = out + rank; }
            __syncthreads();
            if (tid == 0) s_out = out + total;
            __syncthreads();
        }
        if (tid == 0) S->lru_tail = s_out;
        __syncthreads();
    }
}

// Measured duration of the smallest mixed graph that holds `tok` tokens in `rows` rows.
__device__ __forceinline__ uint64_t mixed_cost(const Dev *D, const State *S, uint32_t tok, uint32_t rows) {
    uint32_t k = 0;
    while (k + 1 < D->n_mx && (D->mx_size[k] < tok || D->mx_rows[k] < rows)) ++k;
    return S->gt[D->mx_graph[k]];
}

// Expected accepted drafts of a row that verifies d drafts: the sum over positions j = 1..d of the chance that the
// first j are all accepted. Draft j is accepted (given the ones before it were) less often the deeper it is (Qwen4 MTP:
// 0.70, 0.60, 0.57 at positions 1-3, alone and batched alike), so the chance comes from the measured rate of each
// position over all requests (pos_a / pos_t), scaled by how this request's drafts fare against everyone's (acc /
// acc_all, its rate over about spec_win tries: a copying request accepts far more). spec_win 0: the request's own rate
// at every position (a^j), as before.
// For the decode rows dec[0..n): esum[c] = n + the expected accepted drafts of all rows at cap c (a row verifies
// min(c, its drafts) drafts), dsum[c] = their drafts, c = 1..K; room = min(room, each row's room) for hybrid models.
// One pass with each row's fields read once (thread 0; a pass per cap with global reads cost 60 us at 64 rows).
__device__ __noinline__ void exp_acc_rows(const Dev *D, const State *S, const uint32_t *dec, uint32_t n, uint32_t K,
                                          const uint32_t *s_dl, float *esum, uint32_t *dsum, uint32_t &room) {
    const uint32_t L = D->b.max_model_len;
    float qj[MAX_DRAFT];
    for (uint32_t j = 0; j < K; ++j) qj[j] = S->pos_a[j] / S->pos_t[j];
    const float inv_all = D->spec_win > 0.f && S->acc_all > 0.f ? 1.f / S->acc_all : 0.f;
    for (uint32_t c = 0; c <= K; ++c) { esum[c] = (float)n; dsum[c] = 0; }
    for (uint32_t i = 0; i < n; ++i) {
        const Slot &o = D->slots[dec[i]];
        const uint32_t ri = min(o.max_new - o.gen - 1, L - o.len);
        // hybrid (uniform depth): the context bounds every row's depth; a row near its max_new verifies the depth too
        // (KV slack at admission) and emits only up to max_new (bookkeeping), counting only ri drafts here
        if (D->hybrid) {                                   // positions len-1 .. len-1+cap: in the context and the row's blocks
            const uint32_t kvcap = o.nblocks * D->b.block_size;
            room = min(room, min(L - o.len, kvcap > o.len ? kvcap - o.len : 0u));
        }
        const uint32_t dm = D->spec_method != GCPU_SPEC_EAGLE ? min(s_dl[dec[i]], K)
                          : o.hstep != S->step_id || o.len < 2 ? 0u : min(K, ri);   // = dcap(row, K)
        const float a = o.acc, m = D->spec_req ? a * inv_all : 1.f;
        float pw = 1.f, e = 0.f;
        for (uint32_t c = 1; c <= K; ++c) {
            if (c <= dm) { pw *= inv_all > 0.f ? fminf(0.98f, m * qj[c - 1]) : a; e += pw; }
            esum[c] += e; dsum[c] += min(c, dm);
        }
    }
}

// The token sampled for logits row j of the step that just ran, from the sample kernel's per-slice results (every
// rank's with tensor parallel): greedy, or Gumbel-max over the top-k / top-p candidates (or the whole vocabulary). The
// scheduler's bookkeeping and succ_kernel (successors for CATCHUP graphs) both take it from here.
__device__ __noinline__ uint32_t sample_row(const Dev *D, const State *S, uint32_t j) {
    float bv = -INFINITY; uint32_t bt = 0xFFFFFFFFu;
    const float T = S->lg_temp[j];
    const uint32_t tkp = S->lg_top_kp[j];
    if (T > 0.f && top_kp_active(tkp)) {
        const uint32_t tk_raw = tkp & 0xFFFFu, tp_q16 = tkp >> 16;
        const uint32_t K = (tk_raw > 0u && tk_raw < GCPU_TOP_K_MAX) ? tk_raw : GCPU_TOP_K_MAX;
        const float top_p = (tp_q16 > 0u && tp_q16 < 65535u) ? ((float)tp_q16 / 65535.0f) : 1.0f;
        const uint32_t nsl = D->tp * SAMPLE_SPLIT;
        uint8_t cur[MAX_TP * SAMPLE_SPLIT];
        float gv[GCPU_TOP_K_MAX];
        uint32_t gi[GCPU_TOP_K_MAX];
        for (uint32_t p = 0; p < nsl; ++p) cur[p] = 0;
        uint32_t cnt = 0;
        for (uint32_t m = 0; m < K; ++m) {
            float mv = -INFINITY; uint32_t mi = 0xFFFFFFFFu, best_p = 0xFFFFFFFFu;
            for (uint32_t r = 0; r < D->tp; ++r) {
                for (uint32_t q = 0; q < SAMPLE_SPLIT; ++q) {
                    const uint32_t p = r * SAMPLE_SPLIT + q;
                    if (cur[p] >= K) continue;
                    const size_t off = (size_t)(j * SAMPLE_SPLIT + q) * GCPU_TOP_K_MAX + cur[p];
                    const float vv = __ldcg(&D->parts->tk_val[r][off]);
                    const uint32_t vi = __ldcg(&D->parts->tk_idx[r][off]);
                    if (vi != 0xFFFFFFFFu && is_better(vv, vi, mv, mi)) { mv = vv; mi = vi; best_p = p; }
                }
            }
            if (best_p == 0xFFFFFFFFu) break;
            gv[cnt] = mv; gi[cnt] = mi; cnt++;
            cur[best_p]++;
        }
        if (cnt > 0) {
            const float gmax = gv[0], invT = 1.0f / T;
            float denom = 0.0f;
            if (tk_raw > 0u) {
                for (uint32_t m = 0; m < cnt; ++m) denom += expf((gv[m] - gmax) * invT);
            } else {
                for (uint32_t r = 0; r < D->tp; ++r)
                    for (uint32_t q = 0; q < SAMPLE_SPLIT; ++q) {
                        const float sm = __ldcg(&D->parts->tk_max[r][j * SAMPLE_SPLIT + q]);
                        const float ss = __ldcg(&D->parts->tk_sum[r][j * SAMPLE_SPLIT + q]);
                        if (sm > -INFINITY) denom += ss * expf((sm - gmax) * invT);
                    }
            }
            const uint32_t sd = S->lg_seed[j], st = S->lg_step[j];
            float cum = 0.0f;
            for (uint32_t m = 0; m < cnt; ++m) {
                const float x = gv[m] * invT - logf(-logf(uniform01(sd, st, gi[m])));
                better(bv, bt, x, gi[m]);
                if (denom > 0.0f) cum += expf((gv[m] - gmax) * invT) / denom;
                if (top_p < 1.0f && cum >= top_p) break;
            }
        }
    } else {
        for (uint32_t r = 0; r < D->tp; ++r)
            for (uint32_t q = 0; q < SAMPLE_SPLIT; ++q)
                better(bv, bt, __ldcg(&D->parts->val[r][j * SAMPLE_SPLIT + q]), __ldcg(&D->parts->idx[r][j * SAMPLE_SPLIT + q]));
    }
    return bt == 0xFFFFFFFFu ? 0u : bt;
}

// One GPU: sample_row for every logits row of the step that just ran, one warp per row, into S->lg_tok (the scheduler's
// bookkeeping and succ_kernel read it). The slices' sorted top-K lists are merged by the warp (lane q holds slice q's
// head), the short sequential tail (softmax denominator, top-p, Gumbel) runs on lane 0 in sample_row's order, so the
// token is sample_row's. (sample_row on one thread per row cost the scheduler 0.4-0.6 ms per step with top-k / top-p.)
#define PICK_WARPS 8
__global__ void __launch_bounds__(32 * PICK_WARPS) pick_kernel(const Dev *__restrict__ D) {
    State *S = D->st;
    const uint32_t lane = threadIdx.x & 31, w = threadIdx.x >> 5, j = blockIdx.x * PICK_WARPS + w;
    if (S->op == OP_NONE || j >= S->nlog || !S->lg_on[j]) return;
    __shared__ float s_gv[PICK_WARPS][GCPU_TOP_K_MAX];
    __shared__ uint32_t s_gi[PICK_WARPS][GCPU_TOP_K_MAX];
    const float T = S->lg_temp[j];
    const uint32_t tkp = S->lg_top_kp[j];
    float bv = -INFINITY; uint32_t bt = 0xFFFFFFFFu;
    if (T > 0.f && top_kp_active(tkp)) {
        const uint32_t tk_raw = tkp & 0xFFFFu, tp_q16 = tkp >> 16;
        const uint32_t K = (tk_raw > 0u && tk_raw < GCPU_TOP_K_MAX) ? tk_raw : GCPU_TOP_K_MAX;
        const float top_p = (tp_q16 > 0u && tp_q16 < 65535u) ? ((float)tp_q16 / 65535.0f) : 1.0f;
        uint32_t cur = 0, cnt = 0;
        for (uint32_t m = 0; m < K; ++m) {
            float v = -INFINITY; uint32_t vi = 0xFFFFFFFFu;
            if (lane < SAMPLE_SPLIT && cur < K) {
                const size_t off = (size_t)(j * SAMPLE_SPLIT + lane) * GCPU_TOP_K_MAX + cur;
                v = __ldcg(&D->parts->tk_val[0][off]); vi = __ldcg(&D->parts->tk_idx[0][off]);
            }
            float mv = v; uint32_t mi = vi, ml = lane;
            for (int o = 16; o; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, mv, o);
                const uint32_t oi = __shfl_xor_sync(0xffffffffu, mi, o), ol = __shfl_xor_sync(0xffffffffu, ml, o);
                if (oi != 0xFFFFFFFFu && (mi == 0xFFFFFFFFu || is_better(ov, oi, mv, mi))) { mv = ov; mi = oi; ml = ol; }
            }
            if (mi == 0xFFFFFFFFu) break;
            if (lane == 0) { s_gv[w][cnt] = mv; s_gi[w][cnt] = mi; }
            ++cnt;
            if (lane == ml) ++cur;
        }
        __syncwarp();
        if (lane == 0 && cnt > 0) {
            const float *gv = s_gv[w]; const uint32_t *gi = s_gi[w];
            const float gmax = gv[0], invT = 1.0f / T;
            float denom = 0.0f;
            if (tk_raw > 0u) {
                for (uint32_t m = 0; m < cnt; ++m) denom += expf((gv[m] - gmax) * invT);
            } else {
                for (uint32_t q = 0; q < SAMPLE_SPLIT; ++q) {
                    const float sm = __ldcg(&D->parts->tk_max[0][j * SAMPLE_SPLIT + q]);
                    const float ss = __ldcg(&D->parts->tk_sum[0][j * SAMPLE_SPLIT + q]);
                    if (sm > -INFINITY) denom += ss * expf((sm - gmax) * invT);
                }
            }
            const uint32_t sd = S->lg_seed[j], st = S->lg_step[j];
            float cum = 0.0f;
            for (uint32_t m = 0; m < cnt; ++m) {
                const float x = gv[m] * invT - logf(-logf(uniform01(sd, st, gi[m])));
                better(bv, bt, x, gi[m]);
                if (denom > 0.0f) cum += expf((gv[m] - gmax) * invT) / denom;
                if (top_p < 1.0f && cum >= top_p) break;
            }
        }
    } else {
        if (lane < SAMPLE_SPLIT) {
            bv = __ldcg(&D->parts->val[0][j * SAMPLE_SPLIT + lane]); bt = __ldcg(&D->parts->idx[0][j * SAMPLE_SPLIT + lane]);
        }
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, bt, o);
            better(bv, bt, ov, oi);
        }
    }
    if (lane == 0) S->lg_tok[j] = bt == 0xFFFFFFFFu ? 0u : bt;
}

// dst[0, n) = src[0, n) by the calling warp: four loads in flight per lane.
__device__ __forceinline__ void copy_blocks(int32_t *dst, const uint32_t *src, uint32_t n) {
    for (uint32_t k0 = threadIdx.x % 32; k0 < n; k0 += 128) {
        uint32_t v[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) if (k0 + 32 * u < n) v[u] = src[k0 + 32 * u];
#pragma unroll
        for (int u = 0; u < 4; ++u) if (k0 + 32 * u < n) dst[k0 + 32 * u] = (int32_t)v[u];
    }
}
// ------------------------------------------------------------------------------------------------
// scheduler (one block). Thread 0 makes the decisions from shared-memory copies; per-row and per-block work
// (bookkeeping, token publishing, cache lookups, KV block moves, input-buffer writes) runs on all threads.
__global__ void __launch_bounds__(SCHED_THREADS) sched_kernel(const Dev *__restrict__ D) {
    State *S = D->st;
    GcpuCtrl *ctrl = D->ctrl;
    const uint32_t tid = threadIdx.x, MB = D->b.max_blocks_per_seq, BS = D->b.block_size, NS = D->b.nslots;
    const uint32_t L = D->b.max_model_len, NL = D->b.nlanes;
    const uint64_t t_start = globaltimer();
    __shared__ unsigned long long s_rtail[GCPU_MAX_CLIENTS];   // lanes' req_tail, read once per iteration
    __shared__ unsigned long long s_rhead[GCPU_MAX_CLIENTS];   // lanes' req_head (S->req_head, kept in step)
    __shared__ uint8_t s_lfull[GCPU_MAX_CLIENTS], s_lskip[GCPU_MAX_CLIENTS];   // token ring nearly full; skip lane
    __shared__ uint32_t s_ladd[GCPU_MAX_CLIENTS];              // tokens this iteration's bookkeeping gives each lane
    __shared__ uint32_t s_stop0;                               // ctrl->stop, read once per iteration
    if (tid < NL) s_ladd[tid] = 0;

    if (tid == 0) { S->ncopy = 0; S->nsave = 0; }              // the last iteration's copies have run
    __syncthreads();
    if (D->prefix_cache) cache_upkeep(D, S);

    // ---- 1. bookkeeping of the step that just ran: one thread per row ------------------------
    // A row emits its sampled token; a VERIFY row (last token + d drafts) emits the target's token at each of its
    // positions up to and including the first one that differs from the draft (or ends the turn). With the
    // sampling noise keyed by position, this is exactly the output of decoding one token at a time.
    __shared__ uint32_t s_prod[MAXB], s_fin[MAXB], s_po[MAXB + 1], s_nd, s_nacc, s_pt[8], s_pa[8], s_rlane[MAXB];
    __shared__ uint32_t s_rslot[MAXB], s_ckat[MAXB], s_npub, s_nck, s_nfin;   // row's slot; checkpoint to save (0: none)
    const uint32_t nprev = S->op != OP_NONE ? S->nrows : 0;
    if (tid == 0) { s_nd = 0; s_nacc = 0; s_npub = 0; s_nck = 0; s_nfin = 0; }
    if (tid < 8) { s_pt[tid] = 0; s_pa[tid] = 0; }
    if (tid == 0 && nprev) {
        stat_add(S, GCPU_STAT_SAMPLE_NS, t_start - S->t_sample);
        uint64_t dur = S->t_sample - S->t_end;
        stat_add(S, GCPU_STAT_STEP_NS, dur);
        if (S->dk_run && D->spec_method == GCPU_SPEC_EAGLE) {  // draft replays timed apart from the model step
            const uint64_t td = S->t_fill - S->t_end, per = td / S->dk_run, d0 = S->gt_dr[S->dbi];
            stat_add(S, GCPU_STAT_DRAFT_NS, td);
            S->gt_dr[S->dbi] = (uint32_t)min((unsigned long long)(d0 ? (7 * d0 + per) / 8 : per), 0xFFFFFFFFull);
            dur = S->t_sample - S->t_fill;
        }
        const uint64_t g0 = S->gt[S->graph];                   // the graph just replayed
        const uint64_t ew = g0 ? (7 * g0 + dur) / 8 : dur;
        S->gt[S->graph] = (uint32_t)(ew < 0xFFFFFFFFull ? ew : 0xFFFFFFFFull);
        if (D->tp > 1) {                                       // the other ranks' sampling results of this step
            const uint64_t t0 = globaltimer();
            for (uint32_t r = 1; r < D->tp; ++r)
                while (ld_acquire_sys(&D->parts->done[r]) < S->plan_seq) __nanosleep(100);
            stat_add(S, GCPU_STAT_TP_WAIT_NS, globaltimer() - t0);
        }
    }
    __syncthreads();
    // The lanes' client-written counters and the stop flag come over PCIe (~1-2 us each): read them while the row
    // threads (warps 0-1) do the bookkeeping, on threads that are idle until phase 2 (a barrier waits for loads in
    // flight, so this is where they cost nothing). A record that lands meanwhile is taken at the next iteration. Phase
    // 2 adds the acquire fence where a lane has a new record (its bytes are read after the tail); a stale tok_head only
    // holds a lane back longer.
    // (with more than 127 rows, the threads that read lanes also have a row: still correct, the values are used
    // after the next barrier)
    static_assert(SCHED_THREADS >= 128 + 2 * GCPU_MAX_CLIENTS && MAXB <= SCHED_THREADS, "lane reads use threads 127..; a thread per row");
    uint64_t lane_rd = 0;
    if (tid >= 128 && tid < 128 + NL) lane_rd = ld_relaxed_sys(&ctrl->lane_in[tid - 128].req_tail);
    else if (tid >= 128 + GCPU_MAX_CLIENTS && tid < 128 + GCPU_MAX_CLIENTS + NL)
        lane_rd = ld_relaxed_sys(&ctrl->lane_in[tid - 128 - GCPU_MAX_CLIENTS].tok_head);
    else if (tid == 127) lane_rd = *(volatile uint32_t *)&ctrl->stop;   // (into shared memory in phase 2)
    {
        uint32_t s = 0, ne = 0, flags = 0;
        uint32_t etok[MAX_DRAFT + 1], eidx[MAX_DRAFT + 1], eflg[MAX_DRAFT + 1];
        if (tid < nprev) {
            s = S->rows[tid];
            Slot &sl = D->slots[s];
            const uint32_t nd = S->row_d[tid];
            uint32_t acc = 0;
            if (S->row_sample[tid]) {
                const uint32_t L0 = sl.len;
                for (uint32_t i = 0; i <= nd; ++i) {
                    const uint32_t j = S->row_lg[tid] + i;
                    const uint32_t tok = D->tp <= 1 ? S->lg_tok[j] : sample_row(D, S, j);
                    const uint32_t draft = i < nd ? D->hist[(size_t)s * L + L0 + i] : 0u;
                    D->hist[(size_t)s * L + sl.len] = tok;         // len < max_model_len: max_new is clamped
                    sl.len++;
                    const uint32_t idx = sl.gen++;
                    flags = 0;
                    for (uint32_t e = 0; e < sl.n_eos; ++e) if (tok == sl.eos[e]) flags = GCPU_TOK_EOS | GCPU_TOK_FINAL;
                    if (!flags && sl.gen >= sl.max_new) flags = GCPU_TOK_LENGTH | GCPU_TOK_FINAL;
                    if ((flags & GCPU_TOK_FINAL) && (sl.flags & GCPU_REQF_PARK)) flags |= GCPU_TOK_PARKED;
                    if (idx == 0 && sl.deadline && globaltimer() > sl.deadline) stat_add(S, GCPU_STAT_DEADLINE_MISSES, 1);
                    etok[ne] = tok; eidx[ne] = idx; eflg[ne] = flags; ++ne;
                    if ((flags & GCPU_TOK_FINAL) || i == nd || tok != draft) break;
                    ++acc;
                }
                if (nd) {
                    stat_add(S, GCPU_STAT_DRAFT_TOKENS, nd); stat_add(S, GCPU_STAT_ACCEPTED_TOKENS, acc);
                    // acc: the chance that a draft is accepted given that the ones before it were, which the planner
                    // multiplies per position. Drafts after the first rejected one are never tried, so it is accepted /
                    // positions tried (the accepted ones and the first rejected one), a running ratio over about 6
                    // tries. (accepted / drafted, as before, averages ~0.49 where the rate is 0.65 with 3 drafts, which
                    // made deeper drafts look worse than they are.)
                    const uint32_t tried = acc + (acc < nd ? 1u : 0u);
                    if (D->spec_win > 0.f) {                   // decayed counts, at most spec_win tries
                        float pa = sl.acc * sl.acc_n + (float)acc, pn = sl.acc_n + (float)tried;
                        if (pn > D->spec_win) { pa *= D->spec_win / pn; pn = D->spec_win; }
                        sl.acc = pa / pn; sl.acc_n = pn;
                    } else sl.acc = (6.0f * sl.acc + (float)acc) / (6.0f + (float)tried);
                    atomicAdd(&s_nd, tried); atomicAdd(&s_nacc, acc);
                    for (uint32_t j = 0; j < tried && j < 8; ++j) atomicAdd(&s_pt[j], 1u);
                    for (uint32_t j = 0; j < acc && j < 8; ++j) atomicAdd(&s_pa[j], 1u);
                }
            }
            // KV is valid for the row's input tokens up to the last accepted draft (rejected drafts' entries are
            // overwritten later), and never beyond the history (a turn can end inside the accepted drafts)
            const uint32_t kv = S->row_p0[tid] + S->row_n[tid] - nd + acc;
            sl.kv = min(kv, sl.len - (S->row_sample[tid] ? 1u : 0u));
            // hybrid with speculation (vLLM's scheme): a spec-decode row (VERIFY, and DECODE when speculating)
            // wrote the recurrent state after its i-th token to state column i and its conv window to column 0;
            // the next step reads them at num_accepted - 1. A prefill row leaves num_accepted = 1.
            if (D->hybrid)
                sl.nacc = (S->op == OP_VERIFY || S->op == OP_DECODE) && sl.kv > S->row_p0[tid] ? sl.kv - S->row_p0[tid] : 1u;
            if (sl.kv > S->row_p0[tid]) {                      // EAGLE: the target hidden of the last valid position
                sl.hidx = S->row_qs[tid] + (sl.kv - 1 - S->row_p0[tid]);
                sl.hstep = S->step_id;
            }
            s_prod[tid] = ne; s_rlane[tid] = sl.lane; s_rslot[tid] = s;
            if (ne) atomicAdd(&s_ladd[sl.lane], ne);
            s_fin[tid] = !(flags & GCPU_TOK_FINAL) ? 0u : (flags & GCPU_TOK_PARKED) ? 2u : 1u;
            if (s_fin[tid]) atomicAdd(&s_nfin, 1u);
            // KV blocks this step completed (published to the prefix cache below), and the prompt-cache checkpoint
            // this row reached, if any (saved below, once its prefix is published)
            const uint32_t full = sl.kv / BS, add = D->prefix_cache && full > sl.cached ? full - sl.cached : 0u;
            s_po[tid + 1] = add;
            if (add) atomicAdd(&s_npub, add);
            uint32_t at = 0;
            if (D->n_ck) {
                at = sl.ckpt && sl.kv == sl.ckpt ? sl.ckpt : sl.ckpt2 && sl.kv == sl.ckpt2 ? sl.ckpt2 : 0u;
                if (!at && D->ck_stride && sl.gen == 0 && sl.kv && sl.kv < sl.len && sl.kv % D->ck_stride == 0) at = sl.kv;
                if (at && (sl.cached + add) * BS < at) at = 0;
                if (at) atomicAdd(&s_nck, 1u);
            }
            s_ckat[tid] = at;
        }
        __syncthreads();
        if (ne) {                                              // ring order = row order, per lane
            const uint32_t lane = D->slots[s].lane;
            uint32_t pos = 0;
            for (uint32_t j = 0; j < tid; ++j) pos += s_rlane[j] == lane ? s_prod[j] : 0u;
            const uint64_t rid = D->slots[s].req_id;
            for (uint32_t e = 0; e < ne; ++e) write_tok(D, lane, S->tok_tail[lane] + pos + e, rid, eidx[e], etok[e], eflg[e]);
        }
        __syncthreads();
        if (tid < NL && s_ladd[tid]) S->tok_tail[tid] += s_ladd[tid];   // each lane's tail once
        if (tid == 0) {
            S->op = OP_NONE;
            if (s_nd) S->acc_all = (64.0f * S->acc_all + (float)s_nacc) / (64.0f + (float)s_nd);   // same, over ~64 tries
        }
        if (tid < 8 && s_pt[tid]) { stat_add(S, GCPU_STAT_POS_TRIED + tid, s_pt[tid]); stat_add(S, GCPU_STAT_POS_ACC + tid, s_pa[tid]); }
        if (tid < MAX_DRAFT && s_pt[tid]) {                    // the planner's per-position rates (~1-2k tries each)
            S->pos_t[tid] += (float)s_pt[tid]; S->pos_a[tid] += (float)s_pa[tid];
            if (S->pos_t[tid] > 2048.f) { S->pos_t[tid] *= 0.5f; S->pos_a[tid] *= 0.5f; }
        }
    }
    __syncthreads();
    const uint64_t t_c0 = globaltimer();
    // publish the KV blocks this step completed: hashes in parallel, table inserts in order on thread 0
    __shared__ uint32_t s_prow[MAXB];                          // rows with blocks to publish, in row order
    uint32_t npr = 0;
    if (s_npub) {                                              // (block-uniform: read after a barrier)
        // offsets of the rows' blocks by a parallel scan, and the rows that have any, so thread 0 visits only those
        // (one thread summing and walking every row paid ~70 ns per row)
        const uint32_t cnt = tid < nprev ? s_po[tid + 1] : 0u;
        const uint32_t incl = scan_u32(cnt);
        const uint32_t k = scan_bool(cnt > 0u, &npr);
        if (tid < nprev) { s_po[tid + 1] = incl; if (cnt) s_prow[k] = tid; }
        if (tid == 0) s_po[0] = 0;
        __syncthreads();
        const uint32_t total = s_po[nprev];
        for (uint32_t q = tid; q < total; q += blockDim.x) {
            uint32_t lo = 0, hi = nprev - 1;                   // row of pair q: last r with s_po[r] <= q
            while (lo < hi) { const uint32_t mid = (lo + hi + 1) >> 1; if (s_po[mid] <= q) lo = mid; else hi = mid - 1; }
            const uint32_t s = s_rslot[lo], i = D->slots[s].cached + (q - s_po[lo]);
            const uint32_t b = D->slot_blocks[(size_t)s * MB + i];   // the slot's own block: its tokens go to bk_tok
            D->scr64[q] = block_hash_copy(D, D->hist + (size_t)s * L, i, D->bk_tok + (size_t)b * BS);
        }
        __syncthreads();
        // each row's prefix hashes and table keys (they depend on the tokens only), a thread per row; prefetch the
        // table buckets and the parents' generations, so thread 0's inserts below find them in L2 (~1.1 us -> less
        // per block: a prefill step publishes ~100 blocks)
        for (uint32_t pi = tid; pi < npr; pi += blockDim.x) {
            const uint32_t r = s_prow[pi], s = s_rslot[r];
            Slot &sl = D->slots[s];
            const uint64_t scope = tenant_scope(D, sl);
            const uint32_t *blk = D->slot_blocks + (size_t)s * MB;
            uint64_t P = sl.pfx;
            for (uint32_t q = s_po[r], i = sl.cached; q < s_po[r + 1]; ++q, ++i) {
                P = addm(P, D->scr64[q]);
                const uint64_t key = cache_key(P, i, scope);
                D->scr64[q] = key;
                prefetch_l2(D->ht_key + ((uint32_t)key & D->ht_mask));
                if (i) prefetch_l2(D->bk_gen + blk[i - 1]);
            }
            sl.pfx = P;
        }
        __syncthreads();
        if (tid == 0) {                                        // in row order, as before: the same blocks win dedups
            PubCount n{0u, 0u, 0u, 0u};
            for (uint32_t pi = 0; pi < npr; ++pi) {
                const uint32_t r = s_prow[pi];
                const uint32_t s = s_rslot[r];
                Slot &sl = D->slots[s];
                uint32_t cached = sl.cached;
                for (uint32_t q = s_po[r]; q < s_po[r + 1]; ++q) insert_block(D, S, s, cached++, D->scr64[q], n);
                sl.cached = cached;
            }
            S->ht_live += n.live; S->ht_tombs -= n.tombs;
            stat_add(S, GCPU_STAT_CACHE_INSERTS, n.ins); stat_add(S, GCPU_STAT_CACHE_DEDUPS, n.dedup);
        }
        __syncthreads();
    }
    if (s_nck) {                                               // prompt cache: a row that just completed its checkpoint
        if (tid == 0)                                          // prefix saves its state (before the turn may end)
            for (uint32_t r = 0; r < nprev; ++r)
                if (s_ckat[r]) ck_save(D, S, s_rslot[r], s_ckat[r]);
        __syncthreads();
    }
    if (tid == 0) S->nsave = S->ncopy;                         // restores (admission, below) come after the saves
    for (uint32_t r = 0; s_nfin && r < nprev; ++r) {          // end the finished turns
        if (s_fin[r] == 1) {
            const uint32_t s = S->rows[r];
            release_blocks(D, S, s);
            if (tid == 0) { D->slots[s].state = SLOT_FREE; stat_add(S, GCPU_STAT_FINISHED, 1); }
        } else if (s_fin[r] == 2 && tid == 0) {
            Slot &sl = D->slots[S->rows[r]];
            sl.state = SLOT_PARKED; sl.park_order = S->park_counter++;
            stat_add(S, GCPU_STAT_FINISHED, 1);
        }
    }
    __syncthreads();
    const uint64_t t_ph1 = globaltimer();

    // ---- 2. requests from the lanes' rings ------------------------------------------------------
    // One record at a time, round-robin over lanes, so a lane with a burst cannot starve the others. A lane is
    // skipped for the rest of the iteration when its token ring is nearly full (backpressure: only this lane
    // waits), when its next record is not complete yet (its bytes may still be landing: RDMA and PCIe do not
    // order them for the GPU; waited for up to record_wait_us, then rejected as BAD_RECORD), or when its SUBMIT
    // finds no free slot (it waits, in order).
    if (tid >= 128 && tid < 128 + NL) {
        s_rtail[tid - 128] = lane_rd;
        if (lane_rd != S->req_head[tid - 128]) cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_system);
    } else if (tid >= 128 + GCPU_MAX_CLIENTS && tid < 128 + GCPU_MAX_CLIENTS + NL) {
        const uint32_t c = tid - 128 - GCPU_MAX_CLIENTS;
        const uint64_t h = lane_rd, t = S->tok_tail[c];
        const uint64_t used = (h == GCPU_CLIENT_OFF || h > t) ? 0ull : t - h;   // a free lane never fills
        s_lfull[c] = used + D->lane_reserve > D->b.tok_cap;
        s_lskip[c] = s_lfull[c];
    }
    __shared__ uint32_t s_loffw[2];                            // lanes without a client (two warps' ballots)
    if (tid >= 128 + GCPU_MAX_CLIENTS && tid < 128 + 2 * GCPU_MAX_CLIENTS) {   // warps 6-7, whole warps
        const uint32_t c = tid - 128 - GCPU_MAX_CLIENTS;
        const uint32_t b = __ballot_sync(0xFFFFFFFFu, c < NL && lane_rd == GCPU_CLIENT_OFF);
        if ((c & 31) == 0) s_loffw[c >> 5] = b;
    }
    if (tid < NL) s_rhead[tid] = S->req_head[tid];
    if (tid == 127) s_stop0 = (uint32_t)lane_rd;
    __syncthreads();
    __shared__ int s_have, s_dst, s_wait;
    __shared__ uint32_t s_n, s_sum, s_off, s_free, s_match, s_lane, s_taken, s_badtok;
    __shared__ unsigned long long s_rid;
    __shared__ const volatile uint32_t *s_rec;
    __shared__ uint32_t s_ncan;                                // a CANCEL record marked a slot this iteration
    __shared__ unsigned long long s_loff, s_gone;              // lanes without a client; of them, newly so
    if (tid == 0) {
        s_taken = 0; s_ncan = 0;
        s_loff = (unsigned long long)s_loffw[0] | ((unsigned long long)s_loffw[1] << 32);
        s_gone = s_loff & ~S->lane_off_seen;
        S->lane_off_seen = s_loff;
        for (unsigned long long g = s_gone; g; g &= g - 1) S->lane_epoch[__ffsll((long long)g) - 1]++;
    }
    const bool any_rec = __syncthreads_or(tid < NL && !s_lskip[tid] && s_rhead[tid] < s_rtail[tid]);
    // A client that left (closed its lane, or died and a new client freed its lane) leaves its requests behind:
    // running ones would decode for nobody, parked ones would hold a slot until the engine stops, and the next
    // client of the lane would meet them (its ids are per lane: DUPLICATE, or a RESUME of someone else's
    // conversation). The iteration that first sees the lane free cancels them all. A client claims a free lane only
    // after two iterations (gcpu_core.abi.claim_lane), so this iteration always runs in between.
    if (s_gone) {                                              // (block-uniform)
        for (uint32_t s = tid; s < NS; s += blockDim.x) {
            Slot &sl = D->slots[s];
            if (sl.state != SLOT_FREE && (((s_gone >> sl.owner) | (s_gone >> sl.lane)) & 1ull)) { sl.cancel = 1; s_ncan = 1; }
        }
    }
    for (int k = 0; any_rec && k < ADMIT_PER_ITER + GCPU_MAX_CLIENTS; ++k) {   // bounded: everything that has arrived packs
        if (tid == 0) {                                              // into one step
            s_have = 0; s_sum = 0; s_n = 0; s_free = NONE32; s_match = NONE32; s_badtok = 0;
            for (uint32_t q = 0; q < NL && s_taken < ADMIT_PER_ITER; ++q) {
                const uint32_t c = (S->lane_rr + q) % NL;
                if (s_lskip[c] || s_rhead[c] >= s_rtail[c]) continue;
                s_lane = c; S->lane_rr = (c + 1) % NL;
                s_rec = (const volatile uint32_t *)(D->req_ring + ((size_t)c * D->b.req_cap + s_rhead[c] % D->b.req_cap) *
                                                                      D->req_rec_bytes);
                s_have = 1;
                break;
            }
        }
        __syncthreads();
        if (!s_have) break;
        // the header's words 0..24 (every field used below, and the checksum) into shared memory in one round trip:
        // thread 0 reading the fields one by one from host memory paid ~1-2 us each over PCIe (~23 us per request in
        // a burst of short prompts). The checksum below covers exactly this copy, which the decision then reads.
        __shared__ __align__(16) uint32_t s_hdr[32];
        if (tid <= GCPU_REQ_CHECK_WORDS) s_hdr[tid] = s_rec[tid];
        __syncthreads();
        const uint32_t nrec = s_hdr[0] == GCPU_REQ_MAGIC && s_hdr[6] <= D->b.max_prompt ? s_hdr[6] : 0u;
        const unsigned long long rid = (unsigned long long)s_hdr[2] | ((unsigned long long)s_hdr[3] << 32);
        if (tid == 0) { s_n = nrec; s_rid = rid; }
        uint32_t part = 0, bad = 0;
        for (uint32_t i = tid; i < GCPU_REQ_CHECK_WORDS + nrec; i += blockDim.x) {
            const uint32_t w = i < GCPU_REQ_CHECK_WORDS ? s_hdr[i] : s_rec[32 + i - GCPU_REQ_CHECK_WORDS];
            part += check_term(w, i);
            if (i >= GCPU_REQ_CHECK_WORDS && w >= D->b.vocab_total) bad = 1;   // the embedding has no row for it
        }
        atomicAdd(&s_sum, part);
        if (bad) s_badtok = 1;
        for (uint32_t s = tid; s < NS; s += blockDim.x) {      // a free slot; the live slot with this id
            const Slot &sl = D->slots[s];
            if (sl.state == SLOT_FREE) atomicMin(&s_free, s);
            else if (sl.req_id == rid && sl.owner == s_lane) atomicMin(&s_match, s);   // ids are per lane
        }
        __syncthreads();
        if (tid == 0) {
            s_dst = -1; s_wait = 0;
            const uint32_t lane = s_lane;
            const GcpuReq *h = (const GcpuReq *)s_hdr;
            const uint64_t req_id = s_rid, now = globaltimer();
            const uint32_t type = h->type, n = s_n;
            const bool complete = h->magic == GCPU_REQ_MAGIC && h->seq == s_rhead[lane] && fmix32(s_sum) == h->check &&
                                  h->n_tokens == n;   // a record still landing (its checksum fails) waits
            uint32_t reject = 0;
            if (!complete && (!S->rec_since[lane] || now - S->rec_since[lane] < 1000ull * D->b.record_wait_us)) {
                if (!S->rec_since[lane]) S->rec_since[lane] = now;
                s_wait = 1;
                stat_add(S, GCPU_STAT_RECORD_WAITS, 1);
            } else {
                S->rec_since[lane] = 0;
                const float temp = h->temperature;
                const bool valid = complete && !s_badtok && temp >= 0.f && temp <= 100.f &&   // (NaN fails both)
                                   ((type == GCPU_REQ_SUBMIT && n >= 1) || type == GCPU_REQ_RESUME ||
                                    (type == GCPU_REQ_CANCEL && n == 0));
                if (!valid) reject = GCPU_REJECT_BAD_RECORD;
                else if (type != GCPU_REQ_CANCEL && ((s_loff >> lane) & 1ull) &&   // left behind by a client that
                         ld_relaxed_sys(&ctrl->lane_in[lane].tok_head) == GCPU_CLIENT_OFF)   // closed (re-read after
                    reject = GCPU_REJECT_LANE_CLOSED;                                    // the record's fence)
                else if (type == GCPU_REQ_CANCEL) {
                    if (s_match != NONE32) { D->slots[s_match].cancel = 1; s_ncan = 1; }
                } else {
                    Slot *sl = nullptr;
                    uint32_t len0 = 0;
                    if (type == GCPU_REQ_SUBMIT) {
                        if (s_match != NONE32) reject = GCPU_REJECT_DUPLICATE;
                        else if (s_free == NONE32) s_wait = 1;     // no slot: wait, keep this lane's order
                        else { sl = &D->slots[s_free]; len0 = 0; }
                    } else {
                        if (s_match == NONE32 || D->slots[s_match].state != SLOT_PARKED || D->slots[s_match].cancel)
                            reject = GCPU_REJECT_NOT_PARKED;
                        else { sl = &D->slots[s_match]; len0 = sl->len; }
                    }
                    if (sl) {
                        const uint32_t len = len0 + n;
                        const uint32_t max_new = len < L ? min(h->max_new, L - len) : 0u;   // every token fits the history
                        if (max_new == 0) reject = GCPU_REJECT_TOO_LONG;
                        else if ((len + max_new - 1 + BS - 1) / BS > D->b.nblocks - 1) reject = GCPU_REJECT_NO_CAPACITY;
                        else {
                            if (type == GCPU_REQ_SUBMIT) {
                                sl->req_id = req_id; sl->len = 0; sl->kv = 0; sl->nblocks = 0; sl->cached = 0; sl->pfx = 0;
                                sl->owner = lane; sl->epoch = S->lane_epoch[lane];
                                const uint32_t ck = D->n_ck ? h->ckpt / BS * BS : 0u;   // prompt cache checkpoint
                                sl->ckpt = ck >= BS && ck <= n ? ck : 0u;
                                const uint32_t ce = D->ck_tail ? n / BS * BS : 0u;   // the end of the prompt
                                sl->ckpt2 = ce >= BS && ce > sl->ckpt ? ce : 0u;
                                sl->cancel = 0; sl->acc = S->acc_all; sl->acc_n = 4.0f;
                                stat_add(S, GCPU_STAT_ADMITTED, 1);
                            } else stat_add(S, GCPU_STAT_RESUMED, 1);
                            s_dst = (int)(sl - D->slots); s_off = len0;
                            sl->lane = lane;                       // this turn's tokens go to the lane that asked
                            sl->len = len; sl->state = SLOT_WAIT; sl->gen = 0; sl->max_new = max_new; sl->begun = 0;
                            sl->temperature = h->temperature; sl->seed = h->seed; sl->priority = h->priority;
                            sl->top_kp = h->top_kp;
                            sl->flags = h->flags;
                            sl->deadline = h->deadline_us ? now + 1000ull * h->deadline_us : 0ull;
                            sl->n_eos = h->n_eos < GCPU_MAX_EOS ? h->n_eos : GCPU_MAX_EOS;
                            for (uint32_t e = 0; e < sl->n_eos; ++e) sl->eos[e] = h->eos[e];
                            sl->order = S->admit_counter++;
                            sl->t_ready = now;
                        }
                    }
                }
            }
            if (reject) {
                publish(D, S, lane, req_id, 0, reject, GCPU_TOK_REJECTED | GCPU_TOK_FINAL);
                stat_add(S, GCPU_STAT_REJECTED, 1);
            }
            if (s_wait) s_lskip[lane] = 1;
        }
        __syncthreads();
        if (s_wait) continue;
        if (s_dst >= 0) {
            uint32_t *dst = D->hist + (size_t)s_dst * L + s_off;
            for (uint32_t i = tid; i < s_n; i += blockDim.x) dst[i] = s_rec[32 + i];
        }
        __syncthreads();
        if (tid == 0) { S->req_head[s_lane] = ++s_rhead[s_lane]; s_taken++; }
    }
    __syncthreads();

    // cancellations: answer, free the KV, free the slot
    __shared__ uint32_t s_cl[MAX_SLOTS], s_ncl;
    if (s_ncan) {                                              // (block-uniform: set before the last barrier)
        if (tid == 0) s_ncl = 0;
        __syncthreads();
        for (uint32_t s = tid; s < NS; s += blockDim.x)
            if (D->slots[s].state != SLOT_FREE && D->slots[s].cancel) s_cl[atomicAdd(&s_ncl, 1u)] = s;
        __syncthreads();
        for (uint32_t c = 0; c < s_ncl; ++c) {
            const uint32_t s = s_cl[c];
            if (tid == 0) {
                const Slot &sl = D->slots[s];
                publish(D, S, sl.lane, sl.req_id, sl.gen, 0xFFFFFFFFu, GCPU_TOK_CANCELLED | GCPU_TOK_FINAL);
                stat_add(S, GCPU_STAT_CANCELLED, 1);
            }
            release_blocks(D, S, s);
            if (tid == 0) { D->slots[s].state = SLOT_FREE; D->slots[s].cancel = 0; }
        }
        __syncthreads();
    }
    const uint64_t t_ph2 = globaltimer();

    // GCPU_KV_CHUNK: a running request gets KV a chunk at a time. One without room for its next step gets the next
    // chunk, in scheduling order; when the pool is short, an idle parked agent gives its KV up first, else the running
    // request scheduled last (it may be this one): its blocks stay cached and it waits with its history, then
    // continues from the prefix cache where it was (the sampling noise is keyed by position, so the same tokens).
    if (D->kv_chunk) {
        __shared__ uint32_t s_xl[MAX_SLOTS], s_nx;
        __shared__ int s_xok, s_xv, s_xrun;
        const uint32_t room = step_room(D);
        if (tid == 0) s_nx = 0;
        __syncthreads();
        for (uint32_t s = tid; s < NS; s += blockDim.x) {
            const Slot &sl = D->slots[s];
            if (sl.state == SLOT_RUN && sl.nblocks * BS < sl.len + room && sl.nblocks < turn_blocks(D, sl))
                s_xl[atomicAdd(&s_nx, 1u)] = s;
        }
        __syncthreads();
        if (tid == 0 && s_nx > 1) {                              // scheduling order (few: one chunk lasts many steps)
            const uint64_t now = globaltimer();
            for (uint32_t i = 1; i < s_nx; ++i) {
                const uint32_t x = s_xl[i];
                const uint64_t kx = sched_key(D->slots[x], now);
                uint32_t k = i;
                while (k > 0 && sched_key(D->slots[s_xl[k - 1]], now) > kx) { s_xl[k] = s_xl[k - 1]; --k; }
                s_xl[k] = x;
            }
        }
        __syncthreads();
        for (uint32_t w = 0; w < s_nx; ++w) {
            const uint32_t s = s_xl[w];
            if (D->slots[s].state != SLOT_RUN) continue;         // preempted for an earlier one (read after a barrier)
            const uint32_t want = chunk_blocks(D, D->slots[s]) - D->slots[s].nblocks;
            for (;;) {
                if (tid == 0) {
                    s_xok = (uint64_t)want <= (uint64_t)S->kv_top + S->n_evictable;
                    s_xv = -1;
                    if (!s_xok) {
                        uint64_t best = ~0ull;                   // an idle agent: lowest priority, least recently parked
                        for (uint32_t v = 0; v < NS; ++v) {
                            const Slot &o = D->slots[v];
                            if (o.state != SLOT_PARKED || o.nblocks == 0) continue;
                            const uint64_t key = ((uint64_t)min(o.priority, 255u) << 32) | o.park_order;
                            if (key < best) { best = key; s_xv = (int)v; }
                        }
                        if (s_xv < 0) {                          // else the running request scheduled last
                            const uint64_t now = globaltimer();
                            uint64_t worst = 0;
                            for (uint32_t v = 0; v < NS; ++v) {
                                const Slot &o = D->slots[v];
                                if (o.state != SLOT_RUN || o.nblocks == 0) continue;
                                const uint64_t key = sched_key(o, now);
                                if (s_xv < 0 || key > worst) { worst = key; s_xv = (int)v; }
                            }
                        }
                    }
                    s_xrun = s_xv >= 0 && D->slots[s_xv].state == SLOT_RUN;
                }
                __syncthreads();
                if (s_xok || s_xv < 0) break;
                release_blocks(D, S, (uint32_t)s_xv);
                if (tid == 0) {
                    if (s_xrun) D->slots[s_xv].state = SLOT_WAIT;  // back to the queue, its history kept
                    stat_add(S, GCPU_STAT_PREEMPTIONS, 1);
                }
                __syncthreads();
                if (s_xv == (int)s) break;                       // it was itself the one to wait
            }
            if (s_xok && D->slots[s].state == SLOT_RUN) alloc_blocks(D, S, s, want);
            __syncthreads();
        }
    }

    // KV for waiting requests, in scheduling order. A fresh request (or one whose KV was preempted) first
    // looks its history up in the prefix cache. Strict order: when the first one cannot get its blocks, later
    // ones wait too (no starvation of large requests).
    __shared__ uint32_t s_wl[MAX_SLOTS], s_wait_s[MAX_SLOTS], s_nwait0, s_nw, s_cnt;
    __shared__ int s_ok, s_victim, s_ckv;
    // a slot waits only after a record (SUBMIT, RESUME) or while it waited at the end of the last iteration (its
    // WAITING gauge): otherwise nothing to do here
    if (tid == 0) s_nwait0 = 0;
    if (__syncthreads_or(tid == 0 && (s_taken || S->stat[GCPU_STAT_WAITING]))) {   // (also orders s_nwait0 = 0)
        for (uint32_t s = tid; s < NS; s += blockDim.x)            // waiting requests (parallel scan)
            if (D->slots[s].state == SLOT_WAIT) s_wait_s[atomicAdd(&s_nwait0, 1u)] = s;
        // the best ALLOC_PER_ITER in scheduling order: a thread per waiting request computes its key and rank (keys
        // are unique: they end with the admission order). Thread 0 reading every request's slot and insertion-sorting
        // them took ~0.5 us per request in a burst.
        __shared__ unsigned long long s_wk[MAX_SLOTS], s_wnow;
        if (tid == 0) s_wnow = globaltimer();
        __syncthreads();
        const uint32_t nw0 = s_nwait0;
        if (tid < nw0) s_wk[tid] = sched_key(D->slots[s_wait_s[tid]], s_wnow);
        __syncthreads();
        if (tid < nw0) {
            const uint64_t kj = s_wk[tid];
            uint32_t rank = 0;
            for (uint32_t k = 0; k < nw0; ++k) { const uint64_t kk = s_wk[k]; rank += kk < kj || (kk == kj && k < tid); }
            if (rank < ALLOC_PER_ITER) s_wl[rank] = s_wait_s[tid];
        }
        if (tid == 0) s_nw = min(nw0, (uint32_t)ALLOC_PER_ITER);
        __syncthreads();
        for (uint32_t w = 0; w < s_nw; ++w) {
            const uint32_t s = s_wl[w];
            Slot &sl = D->slots[s];
            const bool fresh = sl.nblocks == 0;
            uint64_t pfx = 0;
            uint32_t hit = fresh && D->prefix_cache ? lookup(D, s, &pfx) : 0u;
            if (D->hybrid && hit) hit = ck_match(D, S, s, hit, &pfx);   // a state exists only at checkpoints
            // hybrid + speculation: spec_k positions of slack, so a VERIFY step at uniform depth never reaches past the
            // request's own blocks when the request is within spec_k tokens of its max_new (its extra drafts are never
            // emitted, but their KV and the side caches derived from it are written); at most max_blocks_per_seq
            const uint32_t slack = D->hybrid && D->n_ver ? min(D->spec_k, (uint32_t)MAX_DRAFT) : 0u;
            const uint32_t have = fresh ? hit : sl.nblocks,
                           total = D->kv_chunk ? max(chunk_blocks(D, sl), have)   // GCPU_KV_CHUNK: one chunk for now
                                               : min((sl.len + sl.max_new - 1 + slack + BS - 1) / BS, MB);
            const uint32_t need = total > have ? total - have : 0u;
            for (;;) {   // enough free + evictable blocks? (found blocks that are evictable now do not count)
                if (tid == 0) s_cnt = 0;
                __syncthreads();
                uint32_t c = 0;
                for (uint32_t i = tid; i < hit; i += blockDim.x) c += D->bk_ref[D->scr32[i]] == 0;
                if (c) atomicAdd(&s_cnt, c);
                __syncthreads();
                if (tid == 0) {
                    s_ok = (uint64_t)need + s_cnt <= (uint64_t)S->kv_top + S->n_evictable;
                    s_victim = -1;
                    if (!s_ok) {   // preempt a parked (idle) agent: lowest priority first, then least recently parked.
                        // Any priority: an idle agent's KV must not keep a waiting request (and the GPU) idle.
                        uint64_t best = ~0ull;
                        for (uint32_t v = 0; v < NS; ++v) {
                            const Slot &o = D->slots[v];
                            if (o.state != SLOT_PARKED || o.nblocks == 0) continue;
                            const uint64_t key = ((uint64_t)min(o.priority, 255u) << 32) | o.park_order;
                            if (key < best) { best = key; s_victim = (int)v; }
                        }
                    }
                    s_ckv = -1;
                    if (!s_ok && s_victim < 0 && D->n_ck) {   // then drop the least recently used prompt-cache checkpoint
                        // (not the most recent one: this admission may just have taken it), which unpins its prefix
                        uint64_t lo = ~0ull, hi = 0;
                        for (uint32_t v = 0; v < D->n_ck; ++v) if (S->ck_valid[v] && S->ck_used[v] > hi) hi = S->ck_used[v];
                        for (uint32_t v = 0; v < D->n_ck; ++v)
                            if (S->ck_valid[v] && S->ck_used[v] < hi && S->ck_used[v] < lo) { lo = S->ck_used[v]; s_ckv = (int)v; }
                    }
                }
                __syncthreads();
                if (s_ok || (s_victim < 0 && s_ckv < 0)) break;
                if (s_victim >= 0) {
                    release_blocks(D, S, (uint32_t)s_victim);
                    if (tid == 0) stat_add(S, GCPU_STAT_PREEMPTIONS, 1);
                } else {
                    if (tid == 0) ck_unpin(D, S, (uint32_t)s_ckv);
                    __syncthreads();
                }
            }
            if (!s_ok) {
                if (!fresh) release_blocks(D, S, s);               // hold nothing while waiting (no deadlock)
                break;
            }
            uint32_t *blk = D->slot_blocks + (size_t)s * MB;
            for (uint32_t i = tid; i < hit; i += blockDim.x) {     // take the cached prefix
                const uint32_t b = D->scr32[i];
                blk[i] = b;
                if (atomicAdd(&D->bk_ref[b], 1u) == 0u) { D->bk_lru[b] = NONE32; atomicSub(&S->n_evictable, 1u); }
            }
            __syncthreads();
            if (tid == 0 && fresh) {
                sl.nblocks = hit; sl.kv = hit * BS; sl.cached = hit; sl.pfx = pfx; sl.rot = 0; sl.nacc = 1;
                stat_add(S, GCPU_STAT_PREFIX_QUERY_TOKENS, sl.len); stat_add(S, GCPU_STAT_PREFIX_HIT_TOKENS, hit * BS);
            }
            __syncthreads();
            alloc_blocks(D, S, s, need);
            if (tid == 0) sl.state = SLOT_RUN;
            __syncthreads();
        }
    }
    const uint64_t t_c1 = globaltimer();

    // ---- 3. choose the next step (continuous batching) ----------------------------------------
    // A mixed step (when a chunk of more than one token is pending): decode rows first, then prefill chunks in
    // scheduling order until the token budget (largest mixed graph) or the row budget is used, like vLLM's
    // chunked prefill. Otherwise a pure decode step in the smallest bucket that holds the rows.
    // If the library's mixed graphs take one row only (no piggybacking), mixed and decode steps alternate.
    __shared__ uint8_t s_st[MAX_SLOTS];                        // 1: decode row, 2: prefill row, 0: not runnable
    __shared__ uint32_t s_kv[MAX_SLOTS], s_nrun, s_npark, s_nwait;
    __shared__ uint32_t s_nheld, s_npf_any;
    __shared__ int s_op, s_graph, s_size, s_rows, s_stop;
    __shared__ unsigned long long s_hold_until;
    if (tid == 0) { s_nrun = 0; s_npark = 0; s_nwait = 0; s_nheld = 0; s_hold_until = 0; s_npf_any = 0; }
    __syncthreads();
    {   // runnable rows; a row whose lane's token ring is nearly full is held back (backpressure, per lane)
        uint32_t nrun = 0, npark = 0, nwait = 0, nheld = 0;
        for (uint32_t s = tid; s < NS; s += blockDim.x) {
            const Slot &sl = D->slots[s];
            const uint32_t st = sl.state;
            const bool held = st == SLOT_RUN && s_lfull[sl.lane];
            s_st[s] = st == SLOT_RUN && !held ? (sl.len - sl.kv == 1 ? 1 : 2) : 0;
            s_kv[s] = sl.kv;
            nrun += st == SLOT_RUN; npark += st == SLOT_PARKED; nwait += st == SLOT_WAIT; nheld += held;
            if (s_st[s] == 2) atomicAdd(&s_npf_any, 1u);
        }
        if (nrun) atomicAdd(&s_nrun, nrun);
        if (npark) atomicAdd(&s_npark, npark);
        if (nwait) atomicAdd(&s_nwait, nwait);
        if (nheld) atomicAdd(&s_nheld, nheld);
    }
    __syncthreads();
    __shared__ uint32_t s_dl[MAX_SLOTS];
    __shared__ unsigned long long s_best;
    // decode rows in round-robin order from S->rr, and prefill rows in the same order (sorted by key below): a
    // compaction over all threads (thread 0 walking every slot cost ~70 ns per slot, a modulo each)
    __shared__ uint32_t s_dec[MAX_SLOTS], s_pfl[MAX_SLOTS], s_ndec, s_npfl, s_wd[NWARPS], s_wp[NWARPS];
    static_assert(MAX_SLOTS <= SCHED_THREADS, "one thread per slot");
    const bool drafting = D->spec_method == GCPU_SPEC_NGRAM && D->spec_k && D->n_ver && s_stop0 == 0;
    for (uint32_t s = tid; s < NS; s += blockDim.x) s_dl[s] = 0;
    {
        const uint32_t rr = S->rr % NS, sl_i = tid < NS ? (rr + tid < NS ? rr + tid : rr + tid - NS) : 0u;
        const uint32_t st = tid < NS ? s_st[sl_i] : 0u, lane = tid & 31, w = tid >> 5, below = (1u << lane) - 1u;
        const uint32_t md = __ballot_sync(0xffffffffu, st == 1), mp = __ballot_sync(0xffffffffu, st == 2);
        if (lane == 0) { s_wd[w] = __popc(md); s_wp[w] = __popc(mp); }
        __syncthreads();
        uint32_t od = 0, op = 0, td = 0, tq = 0;
        for (uint32_t i = 0; i < NWARPS; ++i) { od += i < w ? s_wd[i] : 0u; op += i < w ? s_wp[i] : 0u; td += s_wd[i]; tq += s_wp[i]; }
        if (st == 1) s_dec[od + __popc(md & below)] = sl_i;
        if (st == 2) s_pfl[op + __popc(mp & below)] = sl_i;
        if (tid == 0) { s_ndec = td; s_npfl = tq; }
        __syncthreads();
    }
    // n-gram drafts (prompt lookup) for the decode rows: the earliest occurrence of
    // the longest suffix of nmin..nmax tokens proposes the tokens that followed it (as vLLM's proposer; for text
    // that is being copied, the earliest occurrence is usually the original in the prompt). Drafts are
    // written into the history just past len (the model inputs are read from there; bookkeeping replaces them).
    for (uint32_t j = 0; drafting && j < s_ndec; ++j) {
        const uint32_t s = s_dec[j];
        const Slot &sl = D->slots[s];
        const uint32_t len = sl.len;
        const uint32_t dmax = min(min(D->spec_k, (uint32_t)MAX_DRAFT), min(sl.max_new - sl.gen - 1, L - len));
        if (tid == 0) s_best = 0;
        __syncthreads();
        const uint32_t *h = D->hist + (size_t)s * L;
        if (dmax && len > D->spec_nmin) {
            const uint32_t last = h[len - 1];
            for (uint32_t i = tid; i + 1 < len; i += blockDim.x) {
                if (h[i] != last) continue;
                uint32_t l = 1;
                while (l < D->spec_nmax && l <= i && h[i - l] == h[len - 1 - l]) ++l;
                if (l >= D->spec_nmin) atomicMax(&s_best, ((unsigned long long)l << 32) | (0xFFFFFFFFu - i));
            }
        }
        __syncthreads();
        const uint32_t at = 0xFFFFFFFFu - (uint32_t)s_best, d = s_best ? min(dmax, len - 1 - at) : 0u;
        for (uint32_t q = tid; q < d; q += blockDim.x) D->hist[(size_t)s * L + len + q] = h[at + 1 + q];
        if (tid == 0) s_dl[s] = d;
        __syncthreads();
    }
    __shared__ uint32_t s_fill;                                // plain decode step: its rows are written below
    // prefill rows in scheduling order (ties: round-robin, the order of s_pfl): a thread per row computes its key and
    // its rank (thread 0 reading every row's slot and insertion-sorting them took ~50 us at 64 prefill rows)
    // With them, in that order, what thread 0's choice reads of each row (remaining prompt, priority, deadline), and
    // over all prefill rows the oldest arrival, the pending tokens and the top priority: thread 0 read them from every
    // row's slot in three more loops.
    __shared__ unsigned long long s_now, s_pk[MAX_SLOTS], s_pfdl[MAX_SLOTS], s_pf_old, s_pf_pend;
    __shared__ uint32_t s_pfs[MAX_SLOTS], s_pfrem[MAX_SLOTS], s_pfkv[MAX_SLOTS], s_pfpri[MAX_SLOTS], s_pf_top, s_pf_urg;
    if (tid == 0) { s_now = globaltimer(); s_pf_old = ~0ull; s_pf_pend = 0; s_pf_top = 0; s_pf_urg = 0; }
    __syncthreads();
    {
        const uint32_t npfl = s_npfl;
        uint32_t rem = 0, kv = 0, pri = 0;
        uint64_t dl = 0;
        if (tid < npfl) {
            const Slot &sl = D->slots[s_pfl[tid]];
            s_pk[tid] = prefill_key(D, sl, s_now);
            rem = sl.len - sl.kv; kv = sl.kv; pri = sl.priority; dl = sl.deadline;
            atomicMin(&s_pf_old, (unsigned long long)sl.t_ready); atomicAdd(&s_pf_pend, (unsigned long long)rem);
            atomicMax(&s_pf_top, pri); atomicOr(&s_pf_urg, pri);
        }
        __syncthreads();
        if (tid < npfl) {
            const uint64_t kj = s_pk[tid];
            uint32_t rank = 0;
            for (uint32_t k = 0; k < npfl; ++k) { const uint64_t kk = s_pk[k]; rank += kk < kj || (kk == kj && k < tid); }
            s_pfs[rank] = s_pfl[tid]; s_pfrem[rank] = rem; s_pfkv[rank] = kv; s_pfpri[rank] = pri; s_pfdl[rank] = dl;
        }
        __syncthreads();
    }
    if (tid == 0) {
        const uint64_t t_q0 = globaltimer();
        s_op = OP_NONE; s_graph = -1; s_fill = 0;
        const bool stop = s_stop0 != 0;
        s_stop = stop;
        const uint64_t now = globaltimer();                  // (the keys above used s_now: only their deadline and
                                                             // SRPT terms read it, at 65.5 us and 1 ms resolution)
        if (s_nheld) stat_add(S, GCPU_STAT_BACKPRESSURE_WAITS, 1);
        const uint32_t npf = s_npfl, *pf = s_pfs;
        uint32_t ndec = s_ndec, *dec = s_dec;
        const uint32_t max_dec = D->n_dec ? D->dec_size[D->n_dec - 1] : 0;
        if (ndec > max_dec) {                                  // more decode rows than fit: priority first
            uint64_t dkey[MAX_SLOTS];
            for (uint32_t i = 0; i < ndec; ++i) {
                const uint64_t key = ((uint64_t)(255u - min(D->slots[dec[i]].priority, 255u)) << 32) | i;
                uint32_t k = i; const uint32_t v = dec[i];
                while (k > 0 && dkey[k - 1] > key) { dec[k] = dec[k - 1]; dkey[k] = dkey[k - 1]; --k; }
                dec[k] = v; dkey[k] = key;
            }
        }
        const bool piggyback = D->mx_rows_max > 1;
        const bool can_dec = ndec > 0 && max_dec > 0;
        const bool can_mx = npf > 0 && D->n_mx > 0 && (piggyback || !S->last_was_mixed || !can_dec);
        // Coalescing: when the GPU would otherwise launch a step of only fresh prefills (nothing decoding, no
        // chunk in progress), wait up to coalesce_us after the oldest arrival for more arrivals, so a burst of
        // tool results shares one step instead of queueing behind a step that took only the first one. Not for
        // priority > 0, and not once the pending tokens fill the largest step.
        // Hybrid models (PREFILL graphs, no mixed ones) too: 8 chat prompts submitted together otherwise started a
        // step with the first 2-3 and finished in 2-3 prefill steps between decode steps.
        bool hold = false;
        const bool can_pf = D->hybrid && npf > 0 && D->n_pf > 0;
        if (!stop && (can_mx || can_pf) && ndec == 0 && D->b.coalesce_us) {
            const uint64_t win = 1000ull * D->b.coalesce_us;
            const uint64_t oldest = s_pf_old, pend = s_pf_pend;   // over every prefill row (above)
            const uint32_t urgent = s_pf_urg;
            uint64_t cap_tok = 0; uint32_t cap_rows = 0;        // the largest step
            if (can_pf) {
                for (uint32_t k = 0; k < D->n_pf; ++k) {
                    cap_tok = max(cap_tok, (uint64_t)D->pf_size[k] * D->pf_rows[k]); cap_rows = max(cap_rows, D->pf_rows[k]);
                }
            } else { cap_tok = D->mx_size[D->n_mx - 1]; cap_rows = D->mx_rows_max; }
            if (!urgent && now < oldest + win && pend < cap_tok && npf < cap_rows) {
                hold = true; s_hold_until = oldest + win;
                stat_add(S, GCPU_STAT_COALESCE_HOLDS, 1);
            }
        }
        // drafts a decode row can verify this step: n-gram drafts found above, or (EAGLE) up to k from the draft
        // model when the row's last valid position has a target hidden state from the step just finished
        auto dcap = [&](uint32_t s, uint32_t cap) -> uint32_t {
            const Slot &o = D->slots[s];
            if (D->spec_method != GCPU_SPEC_EAGLE) return min(s_dl[s], cap);
            if (o.hstep != S->step_id || o.len < 2) return 0u;
            return min(cap, min(o.max_new - o.gen - 1, L - o.len));
        };
        const bool eagle_ok = D->spec_method != GCPU_SPEC_EAGLE || (D->n_dr && ndec <= D->dr_size[D->n_dr - 1]);
        // MTP: the last step was a DECODE/VERIFY step of greedy rows only, so its draft-head pass already holds every
        // row's first draft (b.cu_tok): a VERIFY step now needs one draft replay fewer
        const uint32_t skip0 = D->spec_method == GCPU_SPEC_EAGLE && D->b.cu_tok && S->cu_this ? 1u : 0u;
        S->skip0 = 0;
        uint32_t n = 0, used = 0, last = NONE32, nlg = 0;   // nlg: logits rows used
        S->dk_run = 0;
        if (D->hybrid && !stop && npf > 0 && !hold && (ndec == 0 || !S->last_was_mixed)) {
            // Hybrid model: prefill rows of the head row's kind (fresh at kv 0, else continuing), in a PREFILL graph
            // (padding tokens inside a row would run through its recurrent state: they go to padding rows, or, with
            // exact graphs, every row runs exactly T tokens). Alternates with decode steps when decode rows are
            // waiting.
            const Slot &h0 = D->slots[pf[0]];
            if (h0.nacc > 1) {
                // its last step was a spec-decode step that accepted drafts: the prefill kernels read the state at
                // num_accepted 1, so one token goes through a (spec-path) DECODE step first
                const uint32_t s = pf[0];
                S->rows[0] = s; S->row_n[0] = 1; S->row_p0[0] = h0.kv; S->row_sample[0] = h0.len - h0.kv == 1;
                S->row_qs[0] = 0; S->row_qs[1] = 1; S->row_d[0] = 0; S->row_lg[0] = 0;
                n = 1; used = 1; nlg = 1; S->nlog = 1;
                s_op = OP_DECODE; s_graph = D->dec_graph[0]; s_size = D->dec_size[0]; s_rows = D->dec_size[0];
                S->last_was_mixed = 1;
                stat_add(S, GCPU_STAT_DECODE_STEPS, 1); stat_add(S, GCPU_STAT_DECODE_ROWS, 1);
            } else {
            const bool fresh = h0.kv == 0;
            const uint32_t ng = fresh ? D->n_pf : D->n_pc;
            const uint32_t *gT = fresh ? D->pf_size : D->pc_size, *gP = fresh ? D->pf_rows : D->pc_rows;
            const uint32_t *gg = fresh ? D->pf_graph : D->pc_graph;
            uint32_t cand[MAXB], crem[MAXB], nc = 0;           // rows of the head row's kind, in scheduling order;
            for (uint32_t j = 0; j < npf && nc < MAXB; ++j) {  // crem: tokens up to the row's next stop (checkpoint)
                const Slot &o = D->slots[pf[j]];
                if ((o.kv == 0) == fresh && o.nacc <= 1) { cand[nc] = pf[j]; crem[nc] = ck_rem(o, D->ck_stride); ++nc; }
            }
            uint32_t ksel = 0, P = 0, T = 0, tok = 0;
            if (D->pf_pad) {
                // Rows of any length: graph (P, T) takes the first min(P, nc) rows, min(rem, T) tokens each. Pick the
                // most prompt tokens per measured ns, so a burst of short prompts shares one step and a long prompt
                // takes the largest chunk that pays for itself. A larger graph must be 1/32 better (timing noise would
                // otherwise pick graphs with more padding for the same tokens).
                uint64_t best_tok = 0, best_ns = 1;
                uint32_t j = 0, sum = 0, lastT = 0;
                for (uint32_t k = 0; k < ng; ++k) {           // sorted by (T, rows): the prefix sum only grows
                    if (gT[k] != lastT) { lastT = gT[k]; j = 0; sum = 0; }
                    const uint32_t m = min(gP[k], nc);
                    for (; j < m; ++j) sum += min(crem[j], lastT);
                    const uint64_t ns = max(S->gt[gg[k]], 1u);
                    if (sum && (!best_tok || 32ull * sum * best_ns > 33ull * best_tok * ns)) {
                        best_tok = sum; best_ns = ns; ksel = k;
                    }
                }
                T = gT[ksel]; P = min(gP[ksel], nc);
                // Tokens per ns ignores that a row cut at T needs another step (a CONT step, which fresh rows cannot
                // share, after a decode step when rows are decoding) before its first token: 32 prompts of 31-37
                // tokens took 32-token rows and then 1-5-token steps. When one more step would finish the cut rows,
                // take the smallest graph that finishes all P rows now if it costs no more than this step plus that one.
                uint32_t mcut = 0, lmax = 0, cmax = 0;
                for (uint32_t r = 0; r < P; ++r) {
                    cmax = max(cmax, crem[r]);
                    if (crem[r] > T) { ++mcut; lmax = max(lmax, crem[r] - T); }
                }
                if (mcut) {
                    int kc = -1, kf = -1;
                    for (uint32_t k = 0; k < ng; ++k)          // finishes all P rows
                        if (gT[k] >= cmax && gP[k] >= P && (kc < 0 || gT[k] * gP[k] < gT[kc] * gP[kc])) kc = (int)k;
                    for (uint32_t k = 0; k < D->n_pc; ++k)     // the CONT step the cut rows would need
                        if (D->pc_size[k] >= lmax && D->pc_rows[k] >= mcut &&
                            (kf < 0 || D->pc_size[k] * D->pc_rows[k] < D->pc_size[kf] * D->pc_rows[kf])) kf = (int)k;
                    if (kc >= 0 && kf >= 0 &&
                        (uint64_t)max(S->gt[gg[kc]], 1u) <= best_ns + (uint64_t)S->gt[D->pc_graph[kf]]) {
                        ksel = (uint32_t)kc; T = gT[ksel];
                    }
                }
            } else {
                // exact rows: T, the largest single-row graph size that fits the rest of the head row's prompt; the
                // other rows of the same kind with at least T tokens left join it, up to the largest graph of (kind, T)
                const uint32_t rem0 = crem[0];
                for (uint32_t k = 0; k < ng; ++k) if (gP[k] == 1 && gT[k] <= rem0 && gT[k] > T) T = gT[k];
                uint32_t m = 0;
                for (uint32_t j = 0; j < nc; ++j) if (crem[j] >= T) { cand[m] = cand[j]; crem[m] = crem[j]; ++m; }
                nc = m;
                for (uint32_t k = 0; k < ng; ++k) if (gT[k] == T && gP[k] <= nc && gP[k] > P) { P = gP[k]; ksel = k; }
            }
            const uint32_t gsel = gg[ksel];
            for (uint32_t r = 0; r < P; ++r) {
                const Slot &o = D->slots[cand[r]];
                const uint32_t tn = min(crem[r], T);
                S->rows[r] = cand[r]; S->row_n[r] = tn; S->row_p0[r] = o.kv; S->row_sample[r] = tn == o.len - o.kv;
                S->row_qs[r] = tok; S->row_d[r] = 0; S->row_lg[r] = r;
                D->slots[cand[r]].begun = 1;
                tok += tn;
            }
            S->row_qs[P] = tok;
            n = P; used = tok; nlg = P;
            S->nlog = P;
            s_op = OP_MIXED; s_graph = gsel; s_size = D->b.graph_size[gsel]; s_rows = D->b.graph_rows[gsel];
            S->last_was_mixed = 1;
            stat_add(S, GCPU_STAT_MIXED_STEPS, 1); stat_add(S, GCPU_STAT_MIXED_PREFILL_ROWS, P); stat_add(S, GCPU_STAT_PREFILL_TOKENS, tok);
            }
        } else if (!D->hybrid && !stop && can_mx && !hold) {
            const uint32_t T = D->mx_size[D->n_mx - 1];
            const uint32_t R = min(D->mx_rows_max, (uint32_t)MAXB);
            if (piggyback && ndec > 0) {                       // decode rows ride along
                const uint32_t want = min(ndec, min(R - 1, T - 1));
                // with speculation they bring their drafts (within half the token budget and the logits rows)
                uint32_t cap = D->n_ver && D->b.mixed_nlog ? min(D->spec_k, (uint32_t)MAX_DRAFT) : 0u;
                if (D->spec_method == GCPU_SPEC_EAGLE && !(D->n_dr && want <= D->dr_size[D->n_dr - 1])) cap = 0;
                for (; cap > 0; --cap) {
                    uint32_t tok = 0;
                    for (uint32_t i = 0; i < want; ++i) tok += 1 + dcap(dec[i], cap);
                    if (tok <= T / 2 && tok + (R - want) <= D->b.mixed_nlog) break;
                }
                uint32_t dmax = 0;
                for (uint32_t i = 0; i < want; ++i) {
                    const uint32_t s = dec[i], d = cap ? dcap(s, cap) : 0u;
                    S->rows[n] = s; S->row_n[n] = 1 + d; S->row_d[n] = d; S->row_p0[n] = s_kv[s]; S->row_sample[n] = 1;
                    S->row_qs[n] = used; S->row_lg[n] = nlg; ++n; used += 1 + d; nlg += 1 + d; last = s;
                    dmax = max(dmax, d);
                }
                if (dmax && D->spec_method == GCPU_SPEC_EAGLE) {
                    uint32_t g = 0;
                    while (D->dr_size[g] < want) ++g;
                    S->dbi = g; S->dk_run = dmax;
                }
                stat_add(S, GCPU_STAT_MIXED_DECODE_ROWS, n);
            }
            // Prefill batching by cost. When every pending prefill of the top priority class fits this step, the
            // step takes the first batch of the shortest-first batching that minimizes their summed time to first
            // token, by dynamic programming over measured graph durations: a burst of tool results is served
            // small-first in a few steps instead of all waiting for one long step (a step costs a fixed weight
            // pass plus a per-token part). Requests whose deadline the long step would miss, longer prompts
            // (chunked), and engines without graph timings use the order above instead (priority, deadline, FIFO).
            uint32_t m = 0, pick = 0;
            const uint32_t top = s_pf_top;
            uint32_t cand[MAXB], csz[MAXB], cix[MAXB], pre[MAXB + 1];   // cix: the candidate's index in pf
            uint64_t mindl = ~0ull;                            // the candidates' earliest deadline
            bool fits = D->plan != 0;
            for (uint32_t k = 0; k < npf && fits; ++k) {
                if (s_pfpri[k] != top) continue;
                if (m == R - n || s_pfrem[k] > T - used) fits = false;
                else {
                    cand[m] = pf[k]; csz[m] = s_pfrem[k]; cix[m] = k; ++m;
                    if (s_pfdl[k]) mindl = min(mindl, (uint64_t)s_pfdl[k]);
                }
            }
            if (fits && m >= 2 && m <= 64) {                  // (O(m^2) on one thread: more prefills use the order)
                for (uint32_t i = 1; i < m; ++i) {             // shortest first
                    const uint32_t c = cand[i], z = csz[i], x = cix[i];
                    uint32_t k = i;
                    while (k > 0 && csz[k - 1] > z) { cand[k] = cand[k - 1]; csz[k] = csz[k - 1]; cix[k] = cix[k - 1]; --k; }
                    cand[k] = c; csz[k] = z; cix[k] = x;
                }
                pre[0] = 0;
                for (uint32_t i = 0; i < m; ++i) pre[i + 1] = pre[i] + csz[i];
                const uint64_t t_all = mixed_cost(D, S, used + pre[m], n + m);
                if (mindl < now + 2 * t_all) fits = false;    // a deadline-critical candidate: no plan
                if (fits) {
                    uint64_t f[MAXB + 1]; uint32_t ch[MAXB + 1];
                    f[m] = 0;
                    const uint32_t nmx = D->n_mx;
                    for (int i = (int)m - 1; i >= 0; --i) {
                        f[i] = ~0ull; ch[i] = m;
                        // mixed_cost(tok, rows) inline: tok and rows only grow with j, so the graph that holds them
                        // only moves forward (one pass over the graphs per i, not one per candidate: ~170 us -> less
                        // for a burst of 64 short prompts)
                        uint32_t k = 0, ksz = D->mx_size[0], krw = D->mx_rows[0];
                        uint64_t kc = S->gt[D->mx_graph[0]];
                        for (uint32_t j = i + 1; j <= m; ++j) {
                            const uint32_t tok = used + pre[j] - pre[i], rows = n + j - i;
                            if (tok > T || rows > R) break;
                            if (ksz < tok || krw < rows) {
                                while (k + 1 < nmx && (D->mx_size[k] < tok || D->mx_rows[k] < rows)) ++k;
                                ksz = D->mx_size[k]; krw = D->mx_rows[k]; kc = S->gt[D->mx_graph[k]];
                            }
                            const uint64_t c = (uint64_t)(m - i) * kc + f[j];
                            if (c < f[i]) { f[i] = c; ch[i] = j; }
                        }
                    }
                    pick = ch[0];
                    stat_add(S, GCPU_STAT_PLANNED_STEPS, pick < m);
                }
            }
            const uint32_t n_dec_rows = n, used_dec = used;   // (stats once, below: per-row read-modify-writes of
            uint32_t pad_fill = 0;                             // global counters cost ~0.3 us each on one thread)
            if (pick) {
                uint32_t k = 0;                                // graph that holds the planned step: its padding
                while (k + 1 < D->n_mx && (D->mx_size[k] < used + pre[pick] || D->mx_rows[k] < n + pick)) ++k;
                const uint32_t cap = D->mx_size[k], rcap = D->mx_rows[k];
                for (uint32_t j = 0; j < m && n < rcap && used < cap; ++j) {   // goes to the next jobs (partly)
                    if (j >= pick && j > 0) pad_fill += min(csz[j], cap - used);
                    const uint32_t take = min(csz[j], cap - used);
                    S->rows[n] = cand[j]; S->row_n[n] = take; S->row_p0[n] = s_pfkv[cix[j]]; S->row_sample[n] = take == csz[j];
                    D->slots[cand[j]].begun = 1;
                    S->row_qs[n] = used; S->row_d[n] = 0; S->row_lg[n] = nlg++; ++n; used += take;
                }
            } else {
                for (uint32_t k = 0; k < npf && n < R && used < T; ++k) {
                    const uint32_t rem = s_pfrem[k], take = min(rem, T - used);
                    S->rows[n] = pf[k]; S->row_n[n] = take; S->row_p0[n] = s_pfkv[k]; S->row_sample[n] = take == rem;
                    D->slots[pf[k]].begun = 1;
                    S->row_qs[n] = used; S->row_d[n] = 0; S->row_lg[n] = nlg++; ++n; used += take;
                }
            }
            if (pad_fill) stat_add(S, GCPU_STAT_PAD_FILL_TOKENS, pad_fill);
            stat_add(S, GCPU_STAT_MIXED_PREFILL_ROWS, n - n_dec_rows); stat_add(S, GCPU_STAT_PREFILL_TOKENS, used - used_dec);
            S->row_qs[n] = used;
            uint32_t k = 0;                                    // smallest mixed graph that holds the step
            while (k + 1 < D->n_mx && (D->mx_size[k] < used || D->mx_rows[k] < n)) ++k;
            s_op = OP_MIXED; s_graph = D->mx_graph[k]; s_size = D->mx_size[k]; s_rows = D->mx_rows[k];
            S->nlog = nlg;
            S->last_was_mixed = 1;
            stat_add(S, GCPU_STAT_MIXED_STEPS, 1); stat_add(S, GCPU_STAT_MIXED_PAD_TOKENS, s_size - used);
        } else if (!stop && can_dec && D->n_ver && npf == 0 && ndec <= D->ver_rows_max && eagle_ok &&
                   [&] {   // speculate? the draft cap (per row) with the most expected tokens per ns, vs plain decode
                       const uint32_t Tv = D->ver_size[D->n_ver - 1];
                       uint32_t kd = 0;
                       while (kd + 1 < D->n_dec && D->dec_size[kd] < ndec) ++kd;
                       const uint64_t t_dec = S->gt[D->dec_graph[kd]];
                       float best = D->plan && t_dec ? (float)ndec / (float)t_dec : 0.f;
                       int best_cap = -1, best_k = 0;
                       bool any = false;
                       // one pass over the rows: for every cap, the expected tokens (each row's own plus its expected
                       // accepted drafts, exp_acc) and the drafts of all rows; hybrid: uniform depth, every row
                       // verifies exactly cap drafts (its own, then placeholders that are accepted only where the
                       // target predicts the same token), within every row's room
                       const uint32_t K = min(D->spec_k, (uint32_t)MAX_DRAFT);
                       float esum[MAX_DRAFT + 1];
                       uint32_t dsum[MAX_DRAFT + 1];
                       uint32_t room = K;
                       exp_acc_rows(D, S, dec, ndec, K, s_dl, esum, dsum, room);
                       for (uint32_t cap = room; D->hybrid && cap >= 1; --cap) {
                           if (D->spec_force && cap > D->spec_force) continue;
                           const float e_ver = esum[cap];
                           if (!dsum[cap]) break;                 // no drafts at all (none at smaller caps either)
                           any = true;
                           int k = -1;
                           for (uint32_t j = 0; j < D->n_ver; ++j)
                               if (D->ver_cap[j] == cap && D->ver_rows[j] >= ndec && (k < 0 || D->ver_rows[j] < D->ver_rows[k])) k = (int)j;
                           if (k < 0) continue;
                           uint64_t t_ver = S->gt[D->ver_graph[k]];
                           if (D->spec_method == GCPU_SPEC_EAGLE) {    // plus `cap` draft replays
                               uint32_t g = 0;
                               while (D->dr_size[g] < ndec) ++g;
                               t_ver += (uint64_t)(cap - skip0) * S->gt_dr[g];
                               if (D->cu_after && D->cu_of[D->ver_graph[k]] != NONE32) t_ver += S->gt[D->cu_of[D->ver_graph[k]]];
                           }
                           const float rate = D->plan && t_ver ? e_ver / (float)t_ver : e_ver;
                           if (rate > best || (best_cap < 0 && S->declined >= 16) || D->spec_force) {
                               best = rate; best_cap = (int)cap; best_k = k;
                               if (D->spec_force) break;
                           }
                       }
                       for (uint32_t cap = K; !D->hybrid && cap >= 1; --cap) {
                           const uint32_t tok = ndec + dsum[cap];
                           const float e_ver = esum[cap];      // the target's own token per row, plus accepted drafts
                           if (tok == ndec) break;                // no drafts at all
                           any = true;
                           if (tok > Tv) continue;
                           uint32_t k = 0;
                           while (D->ver_size[k] < tok || D->ver_rows[k] < ndec) ++k;
                           uint64_t t_ver = S->gt[D->ver_graph[k]];
                           if (D->spec_method == GCPU_SPEC_EAGLE) {    // plus `cap` draft replays
                               uint32_t g = 0;
                               while (D->dr_size[g] < ndec) ++g;
                               t_ver += (uint64_t)(cap - skip0) * S->gt_dr[g];
                               if (D->cu_after && D->cu_of[D->ver_graph[k]] != NONE32) t_ver += S->gt[D->cu_of[D->ver_graph[k]]];
                           }
                           const float rate = D->plan && t_ver ? e_ver / (float)t_ver : e_ver;
                           if (rate > best || (best_cap < 0 && S->declined >= 16)) {
                               best = rate; best_cap = (int)cap; best_k = (int)k;
                           }
                       }
                       if (best_cap < 0) {
                           // declined although drafts exist: these requests' estimates drift toward the overall
                           // acceptance rate, and every 16th such step speculates anyway (exploration), so one bad
                           // stretch or a pessimistic start cannot switch speculation off
                           if (any) {
                               S->declined++;
                               for (uint32_t i = 0; i < ndec; ++i) {
                                   Slot &o = D->slots[dec[i]];
                                   o.acc += 0.1f * (S->acc_all - o.acc);
                               }
                           }
                           return false;
                       }
                       S->declined = 0;
                       s_size = best_k; s_rows = best_cap;            // remembered for the branch below
                       return true;
                   }()) {
            const uint32_t k = (uint32_t)s_size, cap = (uint32_t)s_rows;
            uint32_t dmax = 0;
            {
                uint32_t room = min(D->spec_k, (uint32_t)MAX_DRAFT), nod = 0;
                for (uint32_t i = 0; i < ndec; ++i) {
                    const Slot &o = D->slots[dec[i]];
                    room = min(room, min(o.max_new - o.gen - 1, L - o.len));
                    nod += dcap(dec[i], cap) < cap;
                }
                stat_add(S, GCPU_STAT_VERIFY_CAP_SUM, cap);
                stat_add(S, GCPU_STAT_VERIFY_ROOM_CLAMPS, room < min(D->spec_k, (uint32_t)MAX_DRAFT));
                stat_add(S, GCPU_STAT_VERIFY_NODRAFT_ROWS, nod);
            }
            for (uint32_t i = 0; i < ndec; ++i) {
                const uint32_t s = dec[i], d = D->hybrid ? cap : dcap(s, cap);
                S->rows[n] = s; S->row_n[n] = 1 + d; S->row_d[n] = d; S->row_p0[n] = s_kv[s]; S->row_sample[n] = 1;
                S->row_qs[n] = used; S->row_lg[n] = used; ++n; used += 1 + d; last = s;
                dmax = max(dmax, d);
            }
            S->row_qs[n] = used;
            if (D->spec_method == GCPU_SPEC_EAGLE) {           // draft replays before the step: bucket for the rows
                uint32_t g = 0;
                while (D->dr_size[g] < n) ++g;
                S->dbi = g; S->skip0 = skip0 && dmax; S->dk_run = dmax - S->skip0;
            }
            s_op = OP_VERIFY; s_graph = D->ver_graph[k]; s_size = D->ver_size[k]; s_rows = D->ver_rows[k];
            S->nlog = used;
            S->last_was_mixed = 0;
            stat_add(S, GCPU_STAT_VERIFY_STEPS, 1); stat_add(S, GCPU_STAT_DECODE_ROWS, n);
        } else if (!stop && can_dec) {
            n = min(ndec, max_dec); used = n; last = dec[n - 1];
            s_fill = 1;                                        // the rows: dec[0, n), written below by all threads
            S->nlog = n;
            uint32_t k = 0;
            while (D->dec_size[k] < n) ++k;
            s_op = OP_DECODE; s_graph = D->dec_graph[k]; s_size = D->dec_size[k]; s_rows = s_size;
            S->last_was_mixed = 0;
            stat_add(S, GCPU_STAT_DECODE_STEPS, 1); stat_add(S, GCPU_STAT_DECODE_ROWS, n);
            stat_add(S, GCPU_STAT_DECODE_PAD_ROWS, s_size - n);
        }
        if (last != NONE32) S->rr = (last + 1) % NS;
        if (s_op == OP_NONE) S->dk_run = 0;
        if (s_op != OP_NONE) S->step_id++;
        S->op = s_op; S->graph = s_graph; S->nrows = n; S->ntok = used;
        if (s_op != OP_NONE) stat_add(S, GCPU_STAT_PH_DECIDE_NS, globaltimer() - t_q0);
    }
    __syncthreads();
    if (s_fill) {                                              // (ordered before phase 4 by the barrier below)
        const uint32_t n = S->nrows;
        for (uint32_t r = tid; r < n; r += blockDim.x) {
            const uint32_t s = s_dec[r];
            S->rows[r] = s; S->row_n[r] = 1; S->row_p0[r] = s_kv[s]; S->row_sample[r] = 1;
            S->row_qs[r] = r; S->row_d[r] = 0; S->row_lg[r] = r;
        }
        if (tid == 0) S->row_qs[n] = n;
    }
    const uint64_t t_s0 = globaltimer();
    if (D->sel.on) {
        if (tid == 0) {                                        // (a SWITCH keeps its value between iterations)
            const uint32_t v = s_graph >= 0 && (uint32_t)s_graph < D->b.n_graphs ? D->sel.br[s_graph] : D->sel.n;
            if (v != S->sel_last || D->b.debug_step) { cudaGraphSetConditional(D->sel.h, v); S->sel_last = v; }
        }
        if (D->spec_method == GCPU_SPEC_EAGLE)
            for (uint32_t j = tid; j < D->spec_k; j += blockDim.x)
                cudaGraphSetConditional(D->sel.dr[j], s_op != OP_NONE && j < S->dk_run ? S->dbi : D->n_dr);
    } else {
    for (uint32_t g = tid; g < D->b.n_graphs; g += blockDim.x)      // (draft graphs have no node here: no handle)
        if (D->b.graph_kind[g] != GCPU_GRAPH_DRAFT && D->b.graph_kind[g] != GCPU_GRAPH_CATCHUP)
            cudaGraphSetConditional(D->if_h[g], (int)g == s_graph ? 1u : 0u);
    if (D->spec_method == GCPU_SPEC_EAGLE)                      // draft replay j of bucket g
        for (uint32_t q = tid; q < D->spec_k * D->n_dr; q += blockDim.x) {
            const uint32_t j = q / D->n_dr, g = q % D->n_dr;
            cudaGraphSetConditional(D->dr_h[j][g], s_op != OP_NONE && g == S->dbi && j < S->dk_run ? 1u : 0u);
        }
    }
    if (tid == 32 && (s_stop || D->b.debug_step)) cudaGraphSetConditional(D->loop_h, 0u);   // it starts at 1 every launch
    if (tid == 0 && s_op != OP_NONE) stat_add(S, GCPU_STAT_PH_SEL_NS, globaltimer() - t_s0);
    __syncthreads();
    const uint64_t t_ph3 = globaltimer();

    // ---- 4. write the library's input buffers (model ABI) in place: all threads ---------------
    // Rows [0, n) hold real sequences; rows [n, R) of the graph are empty (zero query length, seq_len 0);
    // tokens [used, size) are padding written to the trash block 0 and ignored by attention.
    if (s_op != OP_NONE) {
        __shared__ uint32_t s_qs[MAXB + 1], s_rs[MAXB], s_p0[MAXB], s_nb[MAXB];
        const GcpuBoot &b = D->b;
        const uint32_t n = S->nrows, used = S->ntok, size = s_size, R = s_rows;
        for (uint32_t r = tid; r <= n; r += blockDim.x) {
            s_qs[r] = S->row_qs[r];
            if (r < n) { s_rs[r] = S->rows[r]; s_p0[r] = S->row_p0[r]; s_nb[r] = D->slots[S->rows[r]].nblocks; }
        }
        __syncthreads();
        if (tid == 0 && b.cu_tok && !D->cu_after) {            // this step's draft-head pass can give first drafts
            uint32_t g = s_op == OP_VERIFY || s_op == OP_DECODE ? 1u : 0u;
            for (uint32_t r = 0; g && r < n; ++r) g = S->row_sample[r] && D->slots[s_rs[r]].temperature == 0.f;
            S->cu_this = g; *b.cu_greedy = g;
        }
        const bool hyb = D->hybrid != 0;
        int32_t *ids32 = (int32_t *)b.input_ids;
        for (uint32_t t = tid; t < used; t += blockDim.x) {
            uint32_t lo = 0, hi = n - 1;                       // row of token t: last r with s_qs[r] <= t
            while (lo < hi) { const uint32_t mid = (lo + hi + 1) >> 1; if (s_qs[mid] <= t) lo = mid; else hi = mid - 1; }
            const uint32_t s = s_rs[lo], p = s_p0[lo] + (t - s_qs[lo]);
            const uint32_t tok = D->hist[(size_t)s * L + p];
            if (b.ids_i32) ids32[t] = (int32_t)tok; else b.input_ids[t] = tok;
            b.positions[t] = p;
            b.slot_mapping[t] = (int64_t)D->slot_blocks[(size_t)s * MB + p / BS] * BS + p % BS;
            if (hyb) {                                         // the fixed groups (states, circular buffers)
                b.is_padding[t] = 0;
                const uint32_t rot = D->slots[s].rot;
                for (uint32_t g = 0; g < b.nfg; ++g) {
                    const uint64_t blk = fixed_block(b, s, rot, g, 0), bs = b.fg_bs[g];
                    b.sm_base[(size_t)b.fg_sm_row[g] * b.max_tokens + t] = (int64_t)(blk * bs + (b.fg_circular[g] ? p % bs : p));
                }
            }
        }
        // hybrid padding rows on the null block share the step's other tokens: pb + 1 tokens each for the first px,
        // pb for the rest (DECODE steps: 1 each, VERIFY steps: 1 + drafts each; PREFILL graphs with padding rows:
        // at most the graph's tokens per row)
        const uint32_t npad = R > n ? R - n : 0u, left = size - used;
        const uint32_t pb = hyb && npad ? left / npad : 1u, px = hyb && npad ? left % npad : 0u;
        for (uint32_t t = used + tid; t < size; t += blockDim.x) {
            if (b.ids_i32) ids32[t] = 0; else b.input_ids[t] = 0;
            const uint32_t o = t - used, big = px * (pb + 1);
            b.positions[t] = hyb ? (o < big ? o % (pb + 1) : (o - big) % max(pb, 1u)) : 0;
            b.slot_mapping[t] = hyb ? (int64_t)-1 : (int64_t)(t % BS);   // pad -> trash block 0 (hybrid: PAD slot)
            if (hyb) {
                b.is_padding[t] = 1;
                for (uint32_t g = 0; g < b.nfg; ++g) b.sm_base[(size_t)b.fg_sm_row[g] * b.max_tokens + t] = -1;
            }
        }
        const bool verify = s_op == OP_VERIFY;
        for (uint32_t r = tid; r < R; r += blockDim.x) {
            const bool real = r < n;
            // hybrid decode graphs: padding rows are one-token rows on the null block (the recurrent kernels take
            // one token per row); otherwise empty rows
            b.seq_lens[r] = real ? (int32_t)(s_qs[r + 1] - s_qs[r] + s_p0[r]) : (hyb ? (int32_t)(pb + (r - n < px)) : 0);
            if (hyb) {
                const uint32_t rot = real ? D->slots[s_rs[r]].rot : 0u;
                if (b.nacc) b.nacc[r] = real ? (int32_t)D->slots[s_rs[r]].nacc : 1;
                for (uint32_t g = 0; g < b.nfg; ++g)
                    for (uint32_t c = 0; c < b.fg_nblk[g]; ++c)
                        b.fg_bt[g][(size_t)r * b.fg_width[g] + c] = real ? (int32_t)fixed_block(b, s_rs[r], rot, g, c) : 0;
                if (b.ngram_n) {                               // the tokens before the row's first input
                    for (uint32_t k = 1; k <= b.ngram_n; ++k) {
                        const int64_t q = real ? (int64_t)s_p0[r] - k : -1;
                        b.ngram_ctx[(size_t)r * b.ngram_stride + (b.ngram_n - k)] =
                            q >= 0 ? (int32_t)D->hist[(size_t)s_rs[r] * L + q] : (int32_t)b.ngram_eos;
                    }
                }
            }
        }
        if (!verify) {                                          // logits rows: a row's last 1 + d tokens
            const uint32_t G = s_op == OP_MIXED && D->b.mixed_nlog ? D->b.mixed_nlog : R;
            for (uint32_t j = S->nlog + tid; j < G; j += blockDim.x) b.logits_idx[j] = 0;
            for (uint32_t r = tid; r < n; r += blockDim.x)
                for (uint32_t i = 0; i <= S->row_d[r]; ++i)
                    b.logits_idx[S->row_lg[r] + i] = (int64_t)s_qs[r + 1] - 1 - S->row_d[r] + i;
        }
        if (verify) for (uint32_t j = tid; j < size; j += blockDim.x) b.logits_idx[j] = j;   // every token's logits
        if (S->dk_run && D->spec_method == GCPU_SPEC_EAGLE) {  // draft state: replay 0 redoes the last valid position
            const uint32_t B = D->dr_size[S->dbi];             // with its real next token, then one draft per replay
            // skip0: the first draft is cu_tok at the last valid position, so replays start one position later with
            // it as input and the head's hidden state there (d_first 2), writing drafts 2.. (d_step 1)
            const uint32_t k0 = S->skip0;
            for (uint32_t r = tid; r < B; r += blockDim.x) {
                const bool real = r < n && S->row_d[r] > 0;
                const Slot &sl = D->slots[real ? s_rs[r] : 0];
                b.d_ids[r] = real && !k0 ? (int64_t)D->hist[(size_t)s_rs[r] * L + sl.len - 1] : 0;
                b.d_pos[r] = real ? (int64_t)sl.len - 2 + k0 : 0;
                b.d_lim[r] = real ? (int64_t)sl.len - 2 + S->row_d[r] : 0;     // else: KV writes go to the trash block
                b.d_gidx[r] = real ? (int64_t)sl.hidx : 0;
            }
            if (tid == 0) { *b.d_first = 1 + k0; *b.d_step = k0; }
        }
        for (uint32_t r = tid; r < n; r += blockDim.x) {        // sampling parameters of the rows' logits rows
            const Slot &sl = D->slots[s_rs[r]];
            for (uint32_t i = 0; i <= S->row_d[r]; ++i) {
                const uint32_t j = S->row_lg[r] + i;
                S->lg_on[j] = S->row_sample[r]; S->lg_temp[j] = sl.temperature; S->lg_seed[j] = sl.seed;
                S->lg_step[j] = sl.len + i; S->lg_top_kp[j] = sl.top_kp;
            }
        }
        for (uint32_t r = tid; r <= R; r += blockDim.x)
            b.query_start_loc[r] = (int32_t)(r <= n ? s_qs[r] : hyb ? used + (r - n) * pb + min(r - n, px) : used);
        // block tables: only the blocks each row holds. Attention reads a row's table only up to its seq_len
        // (<= its blocks); empty rows have seq_len 0, so stale entries further right are never read.
        // A warp per row, four loads in flight per lane (one row after another on every thread took ~0.3 us per row).
        for (uint32_t r = tid / 32; r < n; r += NWARPS) {
            const uint32_t nb = s_nb[r];
            copy_blocks(b.block_table + (size_t)r * MB, D->slot_blocks + (size_t)s_rs[r] * MB, nb);
            if (hyb) for (uint32_t k = nb + tid % 32; k < MB; k += 32) b.block_table[(size_t)r * MB + k] = 0;   // no stale entries
        }
        if (hyb)                                               // padding rows: all null blocks
            for (uint32_t r = n; r < R; ++r)
                for (uint32_t k = tid; k < MB; k += blockDim.x) b.block_table[(size_t)r * MB + k] = 0;
    }

    // ---- 4b. tensor parallel: publish the step for the other ranks (they copy it over NVLink) ----
    if (D->tp > 1 && (s_op != OP_NONE || s_stop)) {
        GcpuPlan *P = D->tplan;
        const GcpuBoot &b = D->b;
        __syncthreads();                                       // phase 4's writes are done (block scope)
        if (s_op != OP_NONE) {
            const uint32_t n = S->nrows, size = s_size, R = s_rows;
            for (uint32_t t = tid; t < size; t += blockDim.x) {
                D->pl.ids[t] = b.ids_i32 ? (int64_t)((const int32_t *)b.input_ids)[t] : b.input_ids[t];
                D->pl.pos[t] = b.positions[t]; D->pl.slot[t] = b.slot_mapping[t];
            }
            if (D->hybrid) {                                   // followers derive the one-block groups' writes
                for (uint32_t r = tid; r < n; r += blockDim.x) {
                    P->row_slot[r] = S->rows[r]; P->row_rot[r] = D->slots[S->rows[r]].rot; P->row_nacc[r] = D->slots[S->rows[r]].nacc;
                }
                for (uint32_t j = tid; j < R * b.ngram_n; j += blockDim.x)
                    P->ngram[j] = b.ngram_ctx[(size_t)(j / b.ngram_n) * b.ngram_stride + j % b.ngram_n];
            }
            const uint32_t nidx = s_op == OP_VERIFY ? (uint32_t)s_size : s_op == OP_MIXED && D->b.mixed_nlog ? D->b.mixed_nlog : R;
            const uint32_t nlog = S->nlog;
            for (uint32_t r = tid; r < R; r += blockDim.x) P->seq_lens[r] = b.seq_lens[r];
            for (uint32_t j = tid; j < nidx; j += blockDim.x) P->logits_idx[j] = b.logits_idx[j];
            for (uint32_t j = tid; j < nlog; j += blockDim.x) {
                P->lg_temp[j] = S->lg_temp[j]; P->lg_seed[j] = S->lg_seed[j];
                P->lg_step[j] = S->lg_step[j]; P->lg_on[j] = S->lg_on[j]; P->lg_top_kp[j] = S->lg_top_kp[j];
            }
            for (uint32_t r = tid; r <= R; r += blockDim.x) P->qsl[r] = b.query_start_loc[r];
            for (uint32_t r = tid; r < n; r += blockDim.x) { P->nb[r] = D->slots[S->rows[r]].nblocks; P->row_d[r] = S->row_d[r]; }
            if (S->dk_run && D->spec_method == GCPU_SPEC_EAGLE)
                for (uint32_t r = tid; r < D->dr_size[S->dbi]; r += blockDim.x) {
                    P->d_ids[r] = b.d_ids[r]; P->d_pos[r] = b.d_pos[r]; P->d_lim[r] = b.d_lim[r]; P->d_gidx[r] = b.d_gidx[r];
                }
            for (uint32_t r = tid / 32; r < n; r += NWARPS)
                copy_blocks(D->pl.bt + (size_t)r * MB, D->slot_blocks + (size_t)S->rows[r] * MB, D->slots[S->rows[r]].nblocks);
        }
        if (tid == 0) {
            P->op = s_op; P->graph = s_op != OP_NONE ? s_graph : 0u; P->size = s_size; P->rows = s_rows;
            P->n = s_op != OP_NONE ? S->nrows : 0u; P->used = S->ntok; P->stop = s_stop ? 1u : 0u;
            P->nlog = s_op != OP_NONE ? S->nlog : 0u;
            P->nidx = s_op == OP_VERIFY ? (uint32_t)s_size : s_op == OP_MIXED && D->b.mixed_nlog ? D->b.mixed_nlog : (uint32_t)s_rows;
            P->dk_run = s_op != OP_NONE ? S->dk_run : 0u; P->dbi = S->dbi;
            P->dbs = D->spec_method == GCPU_SPEC_EAGLE && s_op != OP_NONE && S->dk_run ? D->dr_size[S->dbi] : 0u;
        }
        __threadfence_system();
        __syncthreads();
        if (tid == 0) { S->plan_seq++; st_release_sys(&P->seq, S->plan_seq); }
    }

    // ---- 5. publish progress; idle wait when there is nothing to do ---------------------------
    __shared__ unsigned long long s_idle_until;   // 0: no idle wait
    __syncthreads();
    if (tid == 0) {
        S->iters++;
        if (s_op == OP_NONE) stat_add(S, GCPU_STAT_IDLE_ITERS, 1);
        else {
            const uint64_t t_ph4 = globaltimer();
            stat_add(S, GCPU_STAT_SCHED_BUSY_NS, t_ph4 - t_start);
            stat_add(S, GCPU_STAT_PH_BOOK_NS, t_c0 - t_start); stat_add(S, GCPU_STAT_PH_ADMIT_NS, t_ph2 - t_ph1);
            stat_add(S, GCPU_STAT_PH_CHOOSE_NS, t_ph3 - t_c1); stat_add(S, GCPU_STAT_PH_WRITE_NS, t_ph4 - t_ph3);
            stat_add(S, GCPU_STAT_PH_CACHE_NS, (t_ph1 - t_c0) + (t_c1 - t_ph2));
        }
        S->stat[GCPU_STAT_ITERS] = S->iters;
        S->stat[GCPU_STAT_KV_FREE_BLOCKS] = S->kv_top;
        S->stat[GCPU_STAT_KV_CACHED_BLOCKS] = S->n_evictable;
        S->stat[GCPU_STAT_ACTIVE] = s_nrun + s_nwait;
        S->stat[GCPU_STAT_PARKED] = s_npark;
        S->stat[GCPU_STAT_WAITING] = s_nwait;
        s_idle_until = 0;
        if (s_op == OP_NONE && !s_stop0 && (s_nrun == 0 || s_hold_until)) {
            uint64_t until = globaltimer() + 1000ull * D->b.idle_poll_us;
            if (s_hold_until) until = min((unsigned long long)until, s_hold_until);
            s_idle_until = until;
        }
    }
    // Every thread's ring writes are visible before any lane's tail moves: the barrier orders them before each
    // publishing thread's release fence, which is cumulative. One fence per publishing thread (in parallel), where a
    // fence on every thread and then a release per store took three system fences in a row.
    __syncthreads();
    if (tid < NL) {
        const uint64_t tt = S->tok_tail[tid], rh = s_rhead[tid];
        cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_system);
        st_relaxed_sys(&ctrl->lane_out[tid].tok_tail, tt);
        st_relaxed_sys(&ctrl->lane_out[tid].req_head, rh);
    }
    if (s_idle_until) {
        // nothing runnable (or a coalescing hold): bounded wait for a new record on any lane, so idle iterations
        // stay cheap. Lanes skipped this iteration (full, incomplete record, waiting for a slot) are re-checked
        // at the next iteration, as are rows held back by a full lane.
        for (;;) {
            bool ev = tid < NL && !s_lskip[tid] && ld_acquire_sys(&ctrl->lane_in[tid].req_tail) != S->req_head[tid];
            if (tid == 0) ev |= *(volatile uint32_t *)&ctrl->stop != 0 || globaltimer() >= s_idle_until;
            if (__syncthreads_or(ev)) break;
            __nanosleep(2000);
        }
    }
    if (tid == 0) {
        S->t_end = globaltimer();
        stat_add(S, GCPU_STAT_GPU_NS, S->t_end - t_start);
    }
    __syncthreads();
    volatile uint64_t *st = (volatile uint64_t *)ctrl->stat;
    for (uint32_t i = tid; i < GCPU_NSTAT; i += blockDim.x) st[i] = S->stat[i];
    if (tid == 0) {
        // an iteration that cancelled a closed lane's requests makes its token tails visible before its heartbeat:
        // a client waiting to claim the lane reads the tail after the heartbeat (abi.claim_lane)
        if (s_gone) __threadfence_system();
        *(volatile uint64_t *)&ctrl->heartbeat = S->iters;
        if (s_stop0) { __threadfence_system(); *(volatile uint32_t *)&ctrl->state = GCPU_STATE_STOPPED; }
    }
}

// ------------------------------------------------------------------------------------------------
// tensor parallel, ranks > 0: follow rank 0's plan
#define FOLLOW_THREADS 1024
struct FState {
    uint64_t plans, steps, skipped;   // plans consumed, model steps run, plans skipped (must stay 0)
    uint32_t op, nlog;                // the step in flight and its logits rows
    uint32_t fill_n;                  // EAGLE: rows whose drafts go into the inputs
    uint32_t row_qs[MAXB + 1], row_d[MAXB];
    float lg_temp[MAXLOG];
    uint32_t lg_seed[MAXLOG], lg_step[MAXLOG], lg_on[MAXLOG], lg_top_kp[MAXLOG];
};
struct FDev {
    GcpuBoot b;
    const GcpuPlan *plan;      // rank 0's plan (peer memory over NVLink)
    PlanArrays pl;             // its arrays (peer memory)
    TpParts *parts;            // rank 0's sampling results (peer memory): this rank writes val/idx[rank], done[rank]
    FState *fs;
    uint32_t n_dr;
    cudaGraphConditionalHandle loop_h;
    cudaGraphConditionalHandle if_h[GCPU_MAX_GRAPHS];
    cudaGraphConditionalHandle dr_h[MAX_DRAFT][GCPU_MAX_GRAPHS];
    GraphSel sel;
};

template <typename T> __device__ __forceinline__ T vload(const T *p) { return *(const volatile T *)p; }

// copy n elements from peer memory: several independent loads in flight per thread (NVLink latency ~1-2 us)
template <typename T, typename U>
__device__ void pull(U *dst, const T *src, uint32_t n) {
    for (uint32_t base = threadIdx.x; base < n; base += blockDim.x * 4) {
        T v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) { const uint32_t i = base + k * blockDim.x; if (i < n) v[k] = vload(src + i); }
#pragma unroll
        for (int k = 0; k < 4; ++k) { const uint32_t i = base + k * blockDim.x; if (i < n) dst[i] = (U)v[k]; }
    }
}

__global__ void __launch_bounds__(FOLLOW_THREADS) follow_kernel(const FDev *__restrict__ D) {
    const GcpuPlan *P = D->plan;
    const GcpuBoot &b = D->b;
    const uint32_t tid = threadIdx.x, MB = b.max_blocks_per_seq;
    __shared__ uint32_t s_op, s_graph, s_size, s_rows, s_n, s_stop, s_total, s_nlog, s_nidx, s_dbi, s_dkr, s_dbs;
    __shared__ uint32_t s_nb[MAXB], s_off[MAXB + 1];
    FState *F = D->fs;
    if (tid == 0) {
        const uint64_t want = F->plans + 1;
        uint64_t got;
        while ((got = ld_acquire_sys(&P->seq)) < want) __nanosleep(500);
        if (got != want) F->skipped += got - want;
        F->plans = got;
        s_op = vload(&P->op); s_graph = vload(&P->graph); s_size = vload(&P->size); s_rows = vload(&P->rows);
        s_n = vload(&P->n); s_stop = vload(&P->stop); s_nlog = vload(&P->nlog); s_nidx = vload(&P->nidx);
        s_dbi = vload(&P->dbi); s_dkr = vload(&P->dk_run); s_dbs = vload(&P->dbs);
        F->op = s_op; F->nlog = s_nlog; F->fill_n = s_dbs ? s_n : 0u;
    }
    __syncthreads();
    if (s_op != OP_NONE) {
        const uint32_t n = s_n, R = s_rows;
        if (tid < n) s_nb[tid] = vload(&P->nb[tid]);
        if (b.ids_i32) pull((int32_t *)b.input_ids, D->pl.ids, s_size); else pull(b.input_ids, D->pl.ids, s_size);
        pull(b.positions, D->pl.pos, s_size);
        pull(b.slot_mapping, D->pl.slot, s_size);
        pull(b.seq_lens, P->seq_lens, R);
        pull(b.logits_idx, P->logits_idx, s_nidx);
        pull(b.query_start_loc, P->qsl, R + 1);
        pull(F->lg_temp, P->lg_temp, s_nlog);
        pull(F->lg_seed, P->lg_seed, s_nlog);
        pull(F->lg_step, P->lg_step, s_nlog);
        pull(F->lg_on, P->lg_on, s_nlog);
        pull(F->lg_top_kp, P->lg_top_kp, s_nlog);
        if (s_dbs) {                                           // EAGLE: this rank's draft state and the fill layout
            pull(b.d_ids, P->d_ids, s_dbs); pull(b.d_pos, P->d_pos, s_dbs);
            pull(b.d_lim, P->d_lim, s_dbs); pull(b.d_gidx, P->d_gidx, s_dbs);
            pull(F->row_qs, P->qsl, n + 1); pull(F->row_d, P->row_d, n);
            if (tid == 0) { *b.d_first = 1; *b.d_step = 0; }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t o = 0;
            for (uint32_t r = 0; r < n; ++r) { s_off[r] = o; o += s_nb[r]; }
            s_off[n] = o; s_total = o;
        }
        __syncthreads();
        // block tables: only the entries each row holds, all rows in parallel
        for (uint32_t base = tid; base < s_total; base += blockDim.x * 4) {
            int32_t v[4]; size_t at[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t i = base + k * blockDim.x;
                if (i >= s_total) continue;
                uint32_t lo = 0, hi = n - 1;
                while (lo < hi) { const uint32_t mid = (lo + hi + 1) >> 1; if (s_off[mid] <= i) lo = mid; else hi = mid - 1; }
                at[k] = (size_t)lo * MB + (i - s_off[lo]);
                v[k] = vload(D->pl.bt + at[k]);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) if (base + k * blockDim.x < s_total) b.block_table[at[k]] = v[k];
        }
        if (b.hybrid) {                                        // as rank 0's phase 4 (see there)
            __shared__ uint32_t s_rslot[MAXB], s_rrot[MAXB], s_qs[MAXB + 1], s_used;
            if (tid < n) { s_rslot[tid] = vload(&P->row_slot[tid]); s_rrot[tid] = vload(&P->row_rot[tid]); }
            if (tid <= n) s_qs[tid] = vload(&P->qsl[tid]);
            if (tid == 0) s_used = vload(&P->used);
            __syncthreads();
            const uint32_t used = s_used;
            for (uint32_t t = tid; t < s_size; t += blockDim.x) {
                const bool real = t < used;
                uint32_t sl = 0, p = 0, rot = 0;
                if (real) {
                    uint32_t lo = 0, hi = n - 1;
                    while (lo < hi) { const uint32_t mid = (lo + hi + 1) >> 1; if (s_qs[mid] <= t) lo = mid; else hi = mid - 1; }
                    sl = s_rslot[lo]; rot = s_rrot[lo]; p = (uint32_t)vload(D->pl.pos + t);
                }
                b.is_padding[t] = real ? 0 : 1;
                for (uint32_t g = 0; g < b.nfg; ++g) {
                    const uint64_t blk = fixed_block(b, sl, rot, g, 0), bs = b.fg_bs[g];
                    b.sm_base[(size_t)b.fg_sm_row[g] * b.max_tokens + t] =
                        real ? (int64_t)(blk * bs + (b.fg_circular[g] ? p % bs : p)) : -1;
                }
            }
            for (uint32_t r = tid; r < R; r += blockDim.x) {
                for (uint32_t g = 0; g < b.nfg; ++g)
                    for (uint32_t c = 0; c < b.fg_nblk[g]; ++c)
                        b.fg_bt[g][(size_t)r * b.fg_width[g] + c] = r < n ? (int32_t)fixed_block(b, s_rslot[r], s_rrot[r], g, c) : 0;
                if (b.nacc) b.nacc[r] = r < n ? (int32_t)vload(&P->row_nacc[r]) : 1;
            }
            for (uint32_t j = tid; j < R * b.ngram_n; j += blockDim.x)
                b.ngram_ctx[(size_t)(j / b.ngram_n) * b.ngram_stride + j % b.ngram_n] = vload(&P->ngram[j]);
            for (uint32_t r = 0; r < R; ++r)                   // no stale entries; padding rows: null blocks
                for (uint32_t k = (r < n ? s_nb[r] : 0u) + tid; k < MB; k += blockDim.x) b.block_table[(size_t)r * MB + k] = 0;
        }
    }
    __syncthreads();
    if (D->sel.on) {
        if (tid == 0)
            cudaGraphSetConditional(D->sel.h, s_op != OP_NONE && s_graph < b.n_graphs ? D->sel.br[s_graph] : D->sel.n);
        if (D->n_dr)
            for (uint32_t j = tid; j < b.spec_k; j += blockDim.x)
                cudaGraphSetConditional(D->sel.dr[j], s_dbs && j < s_dkr ? s_dbi : D->n_dr);
    } else {
    for (uint32_t g = tid; g < b.n_graphs; g += blockDim.x)
        if (b.graph_kind[g] != GCPU_GRAPH_DRAFT && b.graph_kind[g] != GCPU_GRAPH_CATCHUP)
            cudaGraphSetConditional(D->if_h[g], s_op != OP_NONE && g == s_graph ? 1u : 0u);
    for (uint32_t q = tid; q < b.spec_k * D->n_dr; q += blockDim.x) {
        const uint32_t j = q / D->n_dr, g = q % D->n_dr;
        cudaGraphSetConditional(D->dr_h[j][g], s_dbs && g == s_dbi && j < s_dkr ? 1u : 0u);
    }
    }
    if (tid == 0) {
        cudaGraphSetConditional(D->loop_h, s_stop ? 0u : 1u);
        if (s_op != OP_NONE) F->steps++;
    }
}

// MTP with CATCHUP graphs, right after the sample kernel: every token of the DECODE / VERIFY step that just ran gets its
// successor in c_ids (the token sampled at its position, or for a row that was not sampled the next prompt token), and
// the catch-up switch is set to that step's CATCHUP graph, which runs the draft head over the step's tokens while their
// inputs are still in place (the scheduler writes the next step's after it). The sampled successor is the accepted
// draft where drafts were accepted and the row's next token after its last valid position, so the head's outputs there
// are the next step's first drafts, for greedy and sampled rows alike. Idle iterations leave everything as it is.
__global__ void succ_kernel(const Dev *__restrict__ D) {
    State *S = D->st;
    if (S->op == OP_NONE) {
        if (threadIdx.x == 0) cudaGraphSetConditional(D->sel.cu_h, D->sel.cu_n);
        return;
    }
    const bool on = (S->op == OP_VERIFY || S->op == OP_DECODE) && S->graph < D->b.n_graphs && D->cu_of[S->graph] != NONE32;
    if (threadIdx.x == 0) {
        cudaGraphSetConditional(D->sel.cu_h, on ? D->sel.cu_br[D->cu_of[S->graph]] : D->sel.cu_n);
        S->cu_this = on ? 1u : 0u;
    }
    if (!on) return;
    const uint32_t L = D->b.max_model_len, n = S->nrows;
    for (uint32_t t = threadIdx.x; t < S->ntok; t += blockDim.x) {
        uint32_t lo = 0, hi = n - 1;                           // row of token t: last r with row_qs[r] <= t
        while (lo < hi) { const uint32_t mid = (lo + hi + 1) >> 1; if (S->row_qs[mid] <= t) lo = mid; else hi = mid - 1; }
        const uint32_t i = t - S->row_qs[lo], p = S->row_p0[lo] + i;
        uint32_t tok = 0;
        if (S->row_sample[lo] && i <= S->row_d[lo]) tok = D->tp <= 1 ? S->lg_tok[S->row_lg[lo] + i] : sample_row(D, S, S->row_lg[lo] + i);
        else if (p + 1 < L) tok = D->hist[(size_t)S->rows[lo] * L + p + 1];
        D->b.c_ids[t] = tok;
    }
}

// EAGLE: the draft tokens into the VERIFY step's inputs (after each row's last token); rank 0 also puts them into
// the history, where bookkeeping compares them with the target's tokens
__global__ void fill_kernel(const Dev *__restrict__ D) {
    State *S = D->st;
    if (S->op == OP_NONE || (S->dk_run == 0 && !S->skip0)) return;
    if (threadIdx.x == 0) S->t_fill = globaltimer();
    const uint32_t L = D->b.max_model_len, R = D->b.draft_rows;
    for (uint32_t r = threadIdx.x; r < S->nrows; r += blockDim.x) {
        const uint32_t s = S->rows[r], d = S->row_d[r], q = S->row_qs[r], len = D->slots[s].len;
        for (uint32_t j = 0; j < d; ++j) {
            const int64_t v = j == 0 && S->skip0 ? D->b.cu_tok[D->slots[s].hidx] : D->b.d_drafts[(size_t)j * R + r];
            if (D->b.ids_i32) ((int32_t *)D->b.input_ids)[q + 1 + j] = (int32_t)v; else D->b.input_ids[q + 1 + j] = v;
            D->hist[(size_t)s * L + len + j] = (uint32_t)v;
        }
    }
}
__global__ void ffill_kernel(const FDev *__restrict__ D) {
    const FState *F = D->fs;
    if (F->op == OP_NONE || F->fill_n == 0) return;
    const uint32_t R = D->b.draft_rows;
    for (uint32_t r = threadIdx.x; r < F->fill_n; r += blockDim.x)
        for (uint32_t j = 0; j < F->row_d[r]; ++j) {
            const int64_t v = D->b.d_drafts[(size_t)j * R + r];
            if (D->b.ids_i32) ((int32_t *)D->b.input_ids)[F->row_qs[r] + 1 + j] = (int32_t)v;
            else D->b.input_ids[F->row_qs[r] + 1 + j] = v;
        }
}

// after the graph: sample this rank's vocabulary columns of every logits row into rank 0's parts (NVLink)
__global__ void __launch_bounds__(SAMPLE_THREADS) fsample_kernel(const FDev *__restrict__ D) {
    const FState *F = D->fs;
    if (F->op == OP_NONE) return;
    const uint32_t r = D->b.tp_rank;
    sample_block(D->b.logits, D->b.logits_stride, D->b.vocab, D->b.vocab_offset, F->nlog, F->lg_temp, F->lg_seed,
                 F->lg_step, F->lg_on, F->lg_top_kp, D->parts, r, true);
}
__global__ void fdone_kernel(const FDev *__restrict__ D) {
    if (D->fs->op != OP_NONE) st_release_sys(&D->parts->done[D->b.tp_rank], D->fs->plans);
}

// ------------------------------------------------------------------------------------------------
// host side: boot-time only
static char g_err[512];
// CUDA 13 inserted a dependencyData argument after pDependencies in cudaGraphAddNode.
// The call sites below use the 12.x form; keep both toolchains compiling.
#if CUDART_VERSION >= 13000
#define GCPU_GRAPH_ADD_NODE(node, graph, deps, n, params)     cudaGraphAddNode((node), (graph), (deps), nullptr, (n), (params))
#else
#define GCPU_GRAPH_ADD_NODE(node, graph, deps, n, params)     cudaGraphAddNode((node), (graph), (deps), (n), (params))
#endif

#define TRY(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    snprintf(g_err, sizeof g_err, "%s -> %s", #x, cudaGetErrorString(e_)); return -(int)e_ - 1000; } } while (0)
#define CHECK(c, msg) do { if (!(c)) { snprintf(g_err, sizeof g_err, "%s", msg); return -1; } } while (0)

// EAGLE: K rounds of draft replays; round j has one IF node per draft bucket (handle h[j][g]) and waits for round
// j - 1. On return deps holds the last round's nodes.
static int add_draft_chain(cudaGraph_t body, const GcpuBoot &b, const uint32_t *dr_graph, uint32_t n_dr,
                           cudaGraphConditionalHandle (*h)[GCPU_MAX_GRAPHS], std::vector<cudaGraphNode_t> &deps) {
    for (uint32_t j = 0; j < b.spec_k; ++j) {
        std::vector<cudaGraphNode_t> round;
        for (uint32_t g = 0; g < n_dr; ++g) {
            cudaGraphNodeParams ip = {}; ip.type = cudaGraphNodeTypeConditional;
            ip.conditional.handle = h[j][g]; ip.conditional.type = cudaGraphCondTypeIf; ip.conditional.size = 1;
            cudaGraphNode_t in; TRY(GCPU_GRAPH_ADD_NODE(&in, body, deps.data(), deps.size(), &ip));
            cudaGraphNode_t child;
            TRY(cudaGraphAddChildGraphNode(&child, ip.conditional.phGraph_out[0], nullptr, 0, (cudaGraph_t)b.graphs[dr_graph[g]]));
            round.push_back(in);
        }
        deps = round;
    }
    return 0;
}
// SWITCH selection (GraphSel), CUDA 12.8+ (cudaGraphCondTypeSwitch): GCPU_GRAPH_SWITCH=1 on, =0 off; by default on for
// a single GPU (measured on B300); tensor parallel keeps the IF nodes unless it is set (not yet measured there).
static bool want_switch(uint32_t tp) {
#if CUDART_VERSION >= 12080
    const char *e = getenv("GCPU_GRAPH_SWITCH");
    if (e && e[0]) return e[0] != '0';
    return tp <= 1;
#else
    (void)tp;
    return false;
#endif
}
// The handles (before the device copy of the selection): the step switch's branches are the non-draft graphs in order;
// with EAGLE-style drafts, one switch per draft round.
static int prep_switch(cudaGraph_t body, const GcpuBoot &b, uint32_t n_draft_rounds, GraphSel &sel) {
    sel.on = 1; sel.n = 0;
    for (uint32_t g = 0; g < b.n_graphs; ++g)
        sel.br[g] = b.graph_kind[g] != GCPU_GRAPH_DRAFT && b.graph_kind[g] != GCPU_GRAPH_CATCHUP ? sel.n++ : UINT32_MAX;
    sel.cu_n = 0;
    for (uint32_t g = 0; g < b.n_graphs; ++g) sel.cu_br[g] = b.graph_kind[g] == GCPU_GRAPH_CATCHUP ? sel.cu_n++ : UINT32_MAX;
    if (sel.cu_n) TRY(cudaGraphConditionalHandleCreate(&sel.cu_h, body, 0, 0));
    for (uint32_t g = 0; g < b.n_graphs; ++g) if (sel.br[g] == UINT32_MAX) sel.br[g] = sel.n;   // no branch
    TRY(cudaGraphConditionalHandleCreate(&sel.h, body, 0, 0));
    for (uint32_t j = 0; j < n_draft_rounds; ++j) TRY(cudaGraphConditionalHandleCreate(&sel.dr[j], body, 0, 0));
    return 0;
}
#if CUDART_VERSION >= 12080
// The step switch after deps: branch sel.br[g] runs library graph g.
static int add_step_switch(cudaGraph_t body, const GcpuBoot &b, const cudaGraphNode_t *deps, size_t ndeps, const GraphSel &sel,
                           cudaGraphNode_t *out) {
    cudaGraphNodeParams ip = {}; ip.type = cudaGraphNodeTypeConditional;
    ip.conditional.handle = sel.h; ip.conditional.type = cudaGraphCondTypeSwitch; ip.conditional.size = sel.n;
    TRY(GCPU_GRAPH_ADD_NODE(out, body, deps, ndeps, &ip));
    for (uint32_t g = 0; g < b.n_graphs; ++g) {
        if (b.graph_kind[g] == GCPU_GRAPH_DRAFT || b.graph_kind[g] == GCPU_GRAPH_CATCHUP) continue;
        cudaGraphNode_t child;
        TRY(cudaGraphAddChildGraphNode(&child, ip.conditional.phGraph_out[sel.br[g]], nullptr, 0, (cudaGraph_t)b.graphs[g]));
    }
    return 0;
}
// The catch-up switch after deps: branch sel.cu_br[g] runs CATCHUP graph g.
static int add_catchup_switch(cudaGraph_t body, const GcpuBoot &b, const cudaGraphNode_t *deps, size_t ndeps,
                              const GraphSel &sel, cudaGraphNode_t *out) {
    cudaGraphNodeParams ip = {}; ip.type = cudaGraphNodeTypeConditional;
    ip.conditional.handle = sel.cu_h; ip.conditional.type = cudaGraphCondTypeSwitch; ip.conditional.size = sel.cu_n;
    TRY(GCPU_GRAPH_ADD_NODE(out, body, deps, ndeps, &ip));
    for (uint32_t g = 0; g < b.n_graphs; ++g) {
        if (b.graph_kind[g] != GCPU_GRAPH_CATCHUP) continue;
        cudaGraphNode_t child;
        TRY(cudaGraphAddChildGraphNode(&child, ip.conditional.phGraph_out[sel.cu_br[g]], nullptr, 0, (cudaGraph_t)b.graphs[g]));
    }
    return 0;
}
// EAGLE-style draft rounds as switches: round j's branch g replays draft bucket g; each round waits for the previous.
static int add_draft_switch_chain(cudaGraph_t body, const GcpuBoot &b, const uint32_t *dr_graph, uint32_t n_dr,
                                  const GraphSel &sel, std::vector<cudaGraphNode_t> &deps) {
    for (uint32_t j = 0; j < b.spec_k; ++j) {
        cudaGraphNodeParams ip = {}; ip.type = cudaGraphNodeTypeConditional;
        ip.conditional.handle = sel.dr[j]; ip.conditional.type = cudaGraphCondTypeSwitch; ip.conditional.size = n_dr;
        cudaGraphNode_t in; TRY(GCPU_GRAPH_ADD_NODE(&in, body, deps.data(), deps.size(), &ip));
        for (uint32_t g = 0; g < n_dr; ++g) {
            cudaGraphNode_t child;
            TRY(cudaGraphAddChildGraphNode(&child, ip.conditional.phGraph_out[g], nullptr, 0, (cudaGraph_t)b.graphs[dr_graph[g]]));
        }
        deps.assign(1, in);
    }
    return 0;
}
#else
static int add_step_switch(cudaGraph_t, const GcpuBoot &, const cudaGraphNode_t *, size_t, const GraphSel &, cudaGraphNode_t *) {
    return -1;
}
static int add_catchup_switch(cudaGraph_t, const GcpuBoot &, const cudaGraphNode_t *, size_t, const GraphSel &,
                              cudaGraphNode_t *) { return -1; }
static int add_draft_switch_chain(cudaGraph_t, const GcpuBoot &, const uint32_t *, uint32_t, const GraphSel &,
                                  std::vector<cudaGraphNode_t> &) { return -1; }
#endif
static int classify_drafts(const GcpuBoot &b, uint32_t *dr_size, uint32_t *dr_graph, uint32_t *n_dr) {
    std::vector<std::pair<uint32_t, uint32_t>> dr;
    for (uint32_t g = 0; g < b.n_graphs; ++g)
        if (b.graph_kind[g] == GCPU_GRAPH_DRAFT) {
            CHECK(b.graph_size[g] >= 1 && b.graph_size[g] <= b.draft_rows && b.graph_rows[g] == b.graph_size[g], "bad draft graph");
            dr.push_back({b.graph_size[g], g});
        }
    std::sort(dr.begin(), dr.end());
    *n_dr = dr.size();
    for (size_t i = 0; i < dr.size(); ++i) { dr_size[i] = dr[i].first; dr_graph[i] = dr[i].second; }
    if (b.spec_method == GCPU_SPEC_EAGLE) {
        CHECK(!dr.empty() && b.spec_k >= 1 && b.spec_k <= MAX_DRAFT, "EAGLE needs draft graphs and 1 <= spec_k <= 7");
        CHECK(b.d_ids && b.d_pos && b.d_lim && b.d_gidx && b.d_first && b.d_step && b.d_drafts, "EAGLE draft state missing");
    }
    return 0;
}

struct CoreCcLane {
    uint8_t k_c2g[32];
    uint8_t k_g2c[32];
    uint64_t last_seq_in;
    uint64_t req_tail;
    uint64_t tok_head;
    uint32_t ready;
    uint32_t pad;
    NetCcp ccp;
    NetX25519 x25519_ws;
    NetHmac hmac_ws;
};

__device__ static inline void core_cc_nonce(uint8_t out12[12], uint8_t dir, uint64_t seq) {
    out12[0] = dir; out12[1] = 0; out12[2] = 0; out12[3] = 0;
    for (int i = 0; i < 8; i++) out12[4 + i] = (uint8_t)(seq >> (8 * i));
}

__global__ void k_core_cc_seed(NetRng *drbg, const uint8_t *seed32) {
    if (threadIdx.x == 0 && blockIdx.x == 0 && drbg) rng_seed(drbg, seed32);
}

__global__ void k_core_cc_selftest(uint32_t *ok_out) {
    if (threadIdx.x != 0 || blockIdx.x != 0 || !ok_out) return;
    const uint8_t key[32] = {
        0x80,0x81,0x82,0x83,0x84,0x85,0x86,0x87,0x88,0x89,0x8a,0x8b,0x8c,0x8d,0x8e,0x8f,
        0x90,0x91,0x92,0x93,0x94,0x95,0x96,0x97,0x98,0x99,0x9a,0x9b,0x9c,0x9d,0x9e,0x9f};
    const uint8_t nonce[12] = {0x07,0x00,0x00,0x00,0x40,0x41,0x42,0x43,0x44,0x45,0x46,0x47};
    const uint8_t aad[12] = {0x50,0x51,0x52,0x53,0xc0,0xc1,0xc2,0xc3,0xc4,0xc5,0xc6,0xc7};
    const char pt_str[] = "Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";
    const uint8_t exp_tag[16] = {
        0x1a,0xe1,0x0b,0x59,0x4f,0x09,0xe2,0x6a,0x7e,0x90,0x2e,0xcb,0xd0,0x60,0x06,0x91};
    NetCcp ccp;
    uint8_t ct[120], dec[120], tag[16], tag2[16];
    chacha_setkey(&ccp.c, key);
    ccp_crypt(&ccp, nonce, aad, 12, (const uint8_t *)pt_str, ct, 114, false, tag);
    bool ok = nc_ct_eq(tag, exp_tag, 16);
    chacha_setkey(&ccp.c, key);
    ccp_crypt(&ccp, nonce, aad, 12, ct, dec, 114, true, tag2);
    ok = ok && nc_ct_eq(tag2, exp_tag, 16) && nc_ct_eq(dec, (const uint8_t *)pt_str, 114);
    *ok_out = ok ? 0u : 1u;
}

__global__ void k_core_cc_handshake(CoreCcLane *lanes, GcpuCtrl *ctrl, NetRng *drbg, uint32_t lane,
                                    const uint8_t *client_pub32, uint8_t *out48, uint32_t *meta) {
    if (threadIdx.x != 0 || blockIdx.x != 0 || !lanes) return;
    CoreCcLane &L = lanes[lane];
    uint8_t priv[32], pub[32], shared[32], salt[16], prk[32];
    rng_bytes(drbg, priv, 32);
    rng_bytes(drbg, salt, 16);
    bool ok = x25519_base(&L.x25519_ws, pub, priv);
    if (ok) ok = x25519(&L.x25519_ws, shared, priv, client_pub32);
    if (ok) {
        hkdf_extract(&L.hmac_ws, NH_SHA256, salt, 16, shared, 32, prk);
        hkdf_expand(&L.hmac_ws, NH_SHA256, prk, 32, (const uint8_t *)"gcpu-core-c2g", 13, L.k_c2g, 32);
        hkdf_expand(&L.hmac_ws, NH_SHA256, prk, 32, (const uint8_t *)"gcpu-core-g2c", 13, L.k_g2c, 32);
        L.last_seq_in = 0;
        L.req_tail = ctrl->lane_out[lane].req_head;
        L.tok_head = ctrl->lane_out[lane].tok_tail;
        L.ready = 1;
        st_release_sys(&ctrl->lane_in[lane].req_tail, L.req_tail);
        st_release_sys(&ctrl->lane_in[lane].tok_head, L.tok_head);
        nc_cpy(out48, pub, 32);
        nc_cpy(out48 + 32, salt, 16);
        meta[0] = 0;
    } else {
        meta[0] = 1;
    }
    nc_zero(priv, 32); nc_zero(shared, 32); nc_zero(prk, 32);
}

// Decrypt a sealed GcpuReq + prompt token IDs inside GPU HBM, write directly into HBM req_ring, and bump req_tail.
__global__ void k_core_cc_submit(CoreCcLane *lanes, GcpuCtrl *ctrl, uint8_t *req_ring, uint32_t req_cap,
                                 uint32_t req_rec_bytes, uint32_t lane, uint64_t seq, const uint8_t *ct_in,
                                 uint32_t ct_len, const uint8_t *tag_in16, uint8_t *pt_buf, uint32_t *meta) {
    if (threadIdx.x != 0 || blockIdx.x != 0 || !lanes) return;
    CoreCcLane &L = lanes[lane];
    if (!L.ready || seq == 0 || seq <= L.last_seq_in || ct_len < sizeof(GcpuReq) || ct_len > req_rec_bytes) {
        meta[0] = 2; return;
    }
    uint8_t nonce[12], calc_tag[16];
    core_cc_nonce(nonce, 0, seq);
    chacha_setkey(&L.ccp.c, L.k_c2g);
    ccp_crypt(&L.ccp, nonce, (const uint8_t *)"GCPU-CORE-REQ", 13, ct_in, pt_buf, ct_len, true, calc_tag);
    if (!nc_ct_eq(calc_tag, tag_in16, 16)) {
        nc_zero(pt_buf, ct_len);
        meta[0] = 13; return; // EACCES: tampered ciphertext or wrong key/nonce
    }
    // Check ring capacity before committing
    const uint64_t head = ld_acquire_sys(&ctrl->lane_out[lane].req_head);
    if (L.req_tail - head >= req_cap) {
        nc_zero(pt_buf, ct_len);
        meta[0] = 11; return; // EAGAIN: request ring full
    }
    L.last_seq_in = seq;
    // Stamp authoritative ring seq and compute exact GcpuReq checksum inside HBM
    GcpuReq *rec = (GcpuReq *)pt_buf;
    const uint32_t ntok = rec->n_tokens;
    if (sizeof(GcpuReq) + (size_t)ntok * 4u > ct_len) {
        nc_zero(pt_buf, ct_len);
        meta[0] = 3; return;
    }
    rec->magic = GCPU_REQ_MAGIC;
    rec->seq = L.req_tail;
    const uint32_t *w = (const uint32_t *)pt_buf;
    uint32_t sum = 0;
    for (uint32_t i = 0; i < GCPU_REQ_CHECK_WORDS; ++i) sum += check_term(w[i], i);
    const uint32_t *toks = (const uint32_t *)(pt_buf + sizeof(GcpuReq));
    for (uint32_t i = 0; i < ntok; ++i) sum += check_term(toks[i], GCPU_REQ_CHECK_WORDS + i);
    rec->check = fmix32(sum);

    uint8_t *dst = req_ring + ((size_t)lane * req_cap + (L.req_tail % req_cap)) * req_rec_bytes;
    nc_cpy(dst, pt_buf, ct_len);
    nc_zero(pt_buf, ct_len);
    L.req_tail++;
    __threadfence_system();
    st_release_sys(&ctrl->lane_in[lane].req_tail, L.req_tail);
    meta[0] = 0;
}

// Read available GcpuTok records from HBM tok_ring, seal them with ChaCha20-Poly1305 inside HBM, and advance tok_head.
__global__ void k_core_cc_poll(CoreCcLane *lanes, GcpuCtrl *ctrl, const GcpuTok *tok_ring, uint32_t tok_cap,
                               uint32_t lane, uint64_t seq, uint32_t max_toks, uint8_t *pt_buf, uint8_t *ct_out,
                               uint32_t *meta) {
    if (threadIdx.x != 0 || blockIdx.x != 0 || !lanes) return;
    CoreCcLane &L = lanes[lane];
    if (!L.ready || seq == 0) { meta[0] = 2; meta[1] = 0; return; }
    const uint64_t tail = ld_acquire_sys(&ctrl->lane_out[lane].tok_tail);
    uint64_t avail = tail > L.tok_head ? (tail - L.tok_head) : 0ull;
    uint32_t n = avail < (uint64_t)max_toks ? (uint32_t)avail : max_toks;
    if (n == 0) { meta[0] = 0; meta[1] = 0; return; }
    const GcpuTok *base = tok_ring + (size_t)lane * tok_cap;
    GcpuTok *pt = (GcpuTok *)pt_buf;
    for (uint32_t i = 0; i < n; ++i) {
        pt[i] = base[(L.tok_head + i) % tok_cap];
    }
    L.tok_head += n;
    __threadfence_system();
    st_release_sys(&ctrl->lane_in[lane].tok_head, L.tok_head);
    const uint32_t nbytes = n * (uint32_t)sizeof(GcpuTok);
    uint8_t nonce[12];
    core_cc_nonce(nonce, 1, seq);
    chacha_setkey(&L.ccp.c, L.k_g2c);
    ccp_crypt(&L.ccp, nonce, (const uint8_t *)"GCPU-CORE-TOK", 13, pt_buf, ct_out, nbytes, false, ct_out + nbytes);
    nc_zero(pt_buf, nbytes);
    meta[0] = 0;
    meta[1] = n;
}

__global__ void k_core_cc_stop(GcpuCtrl *ctrl, CoreCcLane *lanes, uint32_t nlanes) {
    if (threadIdx.x != 0 || blockIdx.x != 0 || !ctrl) return;
    asm volatile("st.release.sys.u32 [%0], %1;" :: "l"(&ctrl->stop), "r"(1u) : "memory");
    if (lanes) nc_zero(lanes, nlanes * (uint32_t)sizeof(CoreCcLane));
}

struct Engine {
    Dev h;
    Dev *d_dev = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaStream_t stream = nullptr;
    void *shm = nullptr;
    size_t shm_bytes = 0;
    char name[128];
    void *plan_mem = nullptr;  // rank 0 with tp > 1: the published plan
    void *parts_mem = nullptr; // tp == 1: the sampling results
    bool follower = false;     // rank > 0
    void *peer = nullptr;      // follower: rank 0's plan, opened over CUDA IPC
    FDev *d_fdev = nullptr;
    uint64_t *fst = nullptr;
    // Confidential Computing explicit-DMA HBM-only lanes (GCPU_CC_EXPLICIT=1, zero cudaHostRegisterMapped)
    bool cc_explicit = false;
    uint8_t *d_shm = nullptr;
    CoreCcLane *d_cc_lanes = nullptr;
    NetRng *d_cc_drbg = nullptr;
    uint8_t *d_cc_in = nullptr;
    uint8_t *d_cc_out = nullptr;
    uint8_t *d_cc_pt = nullptr;
    uint32_t *d_cc_meta = nullptr;
    size_t cc_buf_bytes = 0;
    cudaStream_t cc_stream = nullptr;
};

// ------------------------------------------------------------------------------------------------
// Captured copies, merged. A model step captured with vLLM's metadata builders inside it (gcpu has no host step to
// run them) carries dozens of tiny device-to-device copies, one per cache group (hybrid models: the recurrent state
// indices of every GDN layer group), each a memcpy node of ~1.4 us that runs alone. gcpu_graph_merge_copies() turns
// every chain of such copy nodes (each the only successor of the one before, on this device, no copy touching another's
// bytes) into one kernel node that does them all; its table travels in the kernel's parameters, so nothing is written
// to device memory while the graph is being built.
#define GCPU_MERGE_MAX 64
struct GcpuCopyEnt { unsigned long long dst, src, dpitch, spitch; uint32_t width, height; };
struct GcpuCopyTab { uint32_t n, pad; GcpuCopyEnt e[GCPU_MERGE_MAX]; };

__global__ void __launch_bounds__(256) multi_copy_kernel(const GcpuCopyTab t) {
    if (blockIdx.x >= t.n) return;
    const GcpuCopyEnt c = t.e[blockIdx.x];
    const size_t total = (size_t)c.width * c.height;
    if (((c.dst | c.src | c.dpitch | c.spitch | c.width) & 3) == 0) {
        const size_t w4 = c.width >> 2;
        for (size_t i = threadIdx.x; i < (total >> 2); i += blockDim.x) {
            const size_t r = i / w4, col = i % w4;
            ((uint32_t *)(c.dst + r * c.dpitch))[col] = ((const uint32_t *)(c.src + r * c.spitch))[col];
        }
    } else {
        for (size_t i = threadIdx.x; i < total; i += blockDim.x) {
            const size_t r = i / c.width, col = i % c.width;
            ((unsigned char *)(c.dst + r * c.dpitch))[col] = ((const unsigned char *)(c.src + r * c.spitch))[col];
        }
    }
}

#if CUDART_VERSION >= 13000
#define GCPU_NODE_DEPS(n, d, c)       cudaGraphNodeGetDependencies((n), (d), nullptr, (c))
#define GCPU_NODE_DEPENDENTS(n, d, c) cudaGraphNodeGetDependentNodes((n), (d), nullptr, (c))
#define GCPU_ADD_DEPS(g, f, t, c)     cudaGraphAddDependencies((g), (f), (t), nullptr, (c))
#else
#define GCPU_NODE_DEPS(n, d, c)       cudaGraphNodeGetDependencies((n), (d), (c))
#define GCPU_NODE_DEPENDENTS(n, d, c) cudaGraphNodeGetDependentNodes((n), (d), (c))
#define GCPU_ADD_DEPS(g, f, t, c)     cudaGraphAddDependencies((g), (f), (t), (c))
#endif

// One copy node as a table entry, if it can be merged: a plain device-to-device copy on the current device, at most
// 2-D, no arrays, at most 1 MiB (larger copies run as well as memcpy nodes).
static bool copy_entry(cudaGraphNode_t nd, int dev, GcpuCopyEnt *e) {
    cudaGraphNodeType t;
    if (cudaGraphNodeGetType(nd, &t) != cudaSuccess || t != cudaGraphNodeTypeMemcpy) return false;
    cudaMemcpy3DParms p = {};
    if (cudaGraphMemcpyNodeGetParams(nd, &p) != cudaSuccess) return false;
    if (p.srcArray || p.dstArray || !p.srcPtr.ptr || !p.dstPtr.ptr) return false;
    if (p.kind != cudaMemcpyDeviceToDevice && p.kind != cudaMemcpyDefault) return false;
    if (p.extent.depth != 1 || !p.extent.width || !p.extent.height || p.srcPos.z || p.dstPos.z) return false;
    if ((size_t)p.extent.width * p.extent.height > (1u << 20) || p.extent.width > 0xffffffffu) return false;
    const size_t sp = p.extent.height > 1 ? p.srcPtr.pitch : p.extent.width, dp = p.extent.height > 1 ? p.dstPtr.pitch : p.extent.width;
    const unsigned long long src = (unsigned long long)p.srcPtr.ptr + p.srcPos.y * p.srcPtr.pitch + p.srcPos.x;
    const unsigned long long dst = (unsigned long long)p.dstPtr.ptr + p.dstPos.y * p.dstPtr.pitch + p.dstPos.x;
    for (unsigned long long a : {src, dst}) {
        cudaPointerAttributes pa = {};
        if (cudaPointerGetAttributes(&pa, (const void *)a) != cudaSuccess) { cudaGetLastError(); return false; }
        if (pa.type != cudaMemoryTypeDevice || pa.device != dev) return false;
    }
    *e = {dst, src, dp, sp, (uint32_t)p.extent.width, (uint32_t)p.extent.height};
    return true;
}

static bool copy_overlaps(const GcpuCopyEnt &a, const GcpuCopyEnt &b) {
    auto span = [](unsigned long long base, unsigned long long pitch, const GcpuCopyEnt &c) {
        return std::make_pair(base, base + (c.height - 1) * pitch + c.width);
    };
    auto hit = [](std::pair<unsigned long long, unsigned long long> x, std::pair<unsigned long long, unsigned long long> y) {
        return x.first < y.second && y.first < x.second;
    };
    const auto ad = span(a.dst, a.dpitch, a), as = span(a.src, a.spitch, a), bd = span(b.dst, b.dpitch, b), bs = span(b.src, b.spitch, b);
    return hit(ad, bd) || hit(ad, bs) || hit(as, bd);
}

// Returns how many copy nodes were merged away (0: nothing to do), or < 0 on an error (gcpu_engine_error() says
// which); after an error the graph may be half rewritten and must not be used.
extern "C" int gcpu_graph_merge_copies(void *graph_h) {
    cudaGraph_t g = (cudaGraph_t)graph_h;
    int dev = -1;
    TRY(cudaGetDevice(&dev));
    size_t n = 0;
    TRY(cudaGraphGetNodes(g, nullptr, &n));
    if (n < 2) return 0;
    std::vector<cudaGraphNode_t> nodes(n);
    TRY(cudaGraphGetNodes(g, nodes.data(), &n));
    std::unordered_map<cudaGraphNode_t, GcpuCopyEnt> ok;
    for (cudaGraphNode_t nd : nodes) { GcpuCopyEnt e; if (copy_entry(nd, dev, &e)) ok[nd] = e; }
    if (ok.size() < 2) return 0;
    auto deps = [](cudaGraphNode_t nd, std::vector<cudaGraphNode_t> &out) -> int {
        size_t k = 0; TRY(GCPU_NODE_DEPS(nd, nullptr, &k)); out.resize(k); if (k) TRY(GCPU_NODE_DEPS(nd, out.data(), &k)); return 0;
    };
    auto dependents = [](cudaGraphNode_t nd, std::vector<cudaGraphNode_t> &out) -> int {
        size_t k = 0; TRY(GCPU_NODE_DEPENDENTS(nd, nullptr, &k)); out.resize(k); if (k) TRY(GCPU_NODE_DEPENDENTS(nd, out.data(), &k)); return 0;
    };
    // a chain link a -> b: b is a's only dependent and a is b's only dependency, both mergeable copies
    std::unordered_map<cudaGraphNode_t, cudaGraphNode_t> next;
    std::unordered_set<cudaGraphNode_t> has_prev;
    std::vector<cudaGraphNode_t> tmp, tmp2;
    for (auto &kv : ok) {
        if (dependents(kv.first, tmp) < 0) return -1;
        if (tmp.size() != 1 || !ok.count(tmp[0])) continue;
        if (deps(tmp[0], tmp2) < 0) return -1;
        if (tmp2.size() != 1 || tmp2[0] != kv.first) continue;
        next[kv.first] = tmp[0];
        has_prev.insert(tmp[0]);
    }
    int merged = 0;
    for (cudaGraphNode_t nd : nodes) {                      // chains in graph order, from their first node
        if (!ok.count(nd) || has_prev.count(nd) || !next.count(nd)) continue;
        std::vector<cudaGraphNode_t> chain{nd};
        for (auto it = next.find(nd); it != next.end(); it = next.find(it->second)) chain.push_back(it->second);
        // cut the chain where a copy touches the bytes of an earlier one in its run (order would then matter)
        size_t i = 0;
        while (i < chain.size()) {
            size_t j = i + 1;
            while (j < chain.size() && j - i < GCPU_MERGE_MAX) {
                bool clash = false;
                for (size_t q = i; q < j && !clash; ++q) clash = copy_overlaps(ok[chain[q]], ok[chain[j]]);
                if (clash) break;
                ++j;
            }
            if (j - i >= 2) {                               // replace chain[i, j) by one kernel node
                std::vector<cudaGraphNode_t> in, out;
                if (deps(chain[i], in) < 0 || dependents(chain[j - 1], out) < 0) return -1;
                GcpuCopyTab tab = {};
                tab.n = (uint32_t)(j - i);
                for (size_t q = i; q < j; ++q) tab.e[q - i] = ok[chain[q]];
                void *args[] = {&tab};
                cudaKernelNodeParams kp = {};
                kp.func = (void *)multi_copy_kernel;
                kp.gridDim = dim3(tab.n); kp.blockDim = dim3(256); kp.kernelParams = args;
                cudaGraphNode_t k;
                TRY(cudaGraphAddKernelNode(&k, g, in.data(), in.size(), &kp));
                for (cudaGraphNode_t o : out) TRY(GCPU_ADD_DEPS(g, &k, &o, 1));
                for (size_t q = i; q < j; ++q) TRY(cudaGraphDestroyNode(chain[q]));
                merged += (int)(j - i);
            }
            i = j;
        }
    }
    return merged;
}

extern "C" const char *gcpu_engine_error() { return g_err; }
extern "C" size_t gcpu_abi_sizes(uint32_t which) {
    return which == 0 ? sizeof(GcpuCtrl) : which == 1 ? sizeof(GcpuReq) : which == 2 ? sizeof(GcpuTok)
         : which == 3 ? sizeof(GcpuBoot) : which == 4 ? GCPU_NSTAT : GCPU_ABI_VERSION;
}

// hybrid: the fixed groups' block layout (see GcpuBoot): offsets of each group's blocks within a slot's range
static uint32_t hybrid_layout(GcpuBoot &b) {
    uint32_t o = 0, smax = 1;
    for (uint32_t g = 0; g < b.nfg && g < GCPU_MAX_FIXED; ++g) {
        const uint32_t n = std::max(1u, b.fg_nblk[g]);
        b.fg_nblk[g] = n; b.fg_off[g] = o; o += n; smax = std::max(smax, n);
    }
    b.fg_spb = o;
    return smax;
}

extern "C" int gcpu_engine_create(const GcpuBoot *bp, const char *shm_name, void **out) {
    const GcpuBoot &b = *bp;
    CHECK(b.n_graphs >= 1 && b.n_graphs <= GCPU_MAX_GRAPHS, "n_graphs out of range");
    CHECK(b.max_rows >= 1 && b.max_rows <= MAXB, "max_rows must be in [1, 256]");
    CHECK(b.nblocks >= 2 && b.block_size >= 1 && b.max_blocks_per_seq >= 1, "bad KV geometry");
    CHECK((uint64_t)b.max_blocks_per_seq * b.block_size >= b.max_model_len, "max_blocks_per_seq * block_size < max_model_len");
    CHECK(b.max_prompt >= 1 && b.max_prompt <= b.max_model_len, "bad max_prompt");
    CHECK((uint64_t)b.nslots * b.max_blocks_per_seq + b.nblocks < (1ull << 30), "KV geometry too large");
    CHECK(b.tp_size >= 1 && b.tp_size <= 8 && b.tp_rank == 0, "the scheduling engine is tensor-parallel rank 0");
    Engine *E = new Engine{};
    Dev &d = E->h;
    d.b = b;
    d.tp = b.tp_size;
    CHECK(b.nslots >= 1 && b.nslots <= MAX_SLOTS, "nslots must be in [1, 256]");
    CHECK(b.max_logits >= b.max_rows && b.max_logits <= MAXLOG, "max_logits must be in [max_rows, 1024]");
    CHECK(b.vocab >= 1 && b.vocab <= b.logits_stride && b.vocab_offset + b.vocab <= b.vocab_total, "bad vocabulary shard");
    if (d.tp > 1) {
        TRY(cudaMalloc(&E->plan_mem, plan_bytes(b)));
        TRY(cudaMemset(E->plan_mem, 0, plan_bytes(b)));
        d.tplan = (GcpuPlan *)E->plan_mem; d.pl = plan_arrays(E->plan_mem, b);
        d.parts = (TpParts *)((uint8_t *)E->plan_mem + plan_parts_off(b));
    } else {
        TRY(cudaMalloc(&E->parts_mem, sizeof(TpParts)));
        TRY(cudaMemset(E->parts_mem, 0, sizeof(TpParts)));
        d.parts = (TpParts *)E->parts_mem;
    }
    d.spec_k = std::min(b.spec_k, (uint32_t)MAX_DRAFT);
    { const char *ti = getenv("GCPU_TENANT_ISOLATION"); d.tenant_scope = ti && atoi(ti) ? 1u : 0u; }
    d.spec_method = b.spec_method;
    { const int rc = classify_drafts(b, d.dr_size, d.dr_graph, &d.n_dr); if (rc) return rc; }
    d.spec_nmin = std::max(1u, b.spec_nmin); d.spec_nmax = std::max(d.spec_nmin, b.spec_nmax);
    std::vector<std::pair<uint32_t, uint32_t>> dec, mx, ver, pfv, pcv;
    for (uint32_t g = 0; g < b.n_graphs; ++g) {
        CHECK(b.graphs[g], "null graph");
        if (b.graph_kind[g] == GCPU_GRAPH_DECODE) {
            CHECK(b.graph_size[g] >= 1 && b.graph_size[g] <= b.max_rows && b.graph_size[g] <= b.max_tokens, "decode bucket too large");
            CHECK(b.graph_rows[g] == b.graph_size[g], "decode graph rows must equal its size");
            dec.push_back({b.graph_size[g], g});
        } else if (b.graph_kind[g] == GCPU_GRAPH_MIXED) {
            CHECK(b.graph_size[g] >= 1 && b.graph_size[g] <= b.max_tokens, "mixed graph too large");
            CHECK(b.graph_rows[g] >= 1 && b.graph_rows[g] <= b.max_rows, "mixed graph rows out of range");
            mx.push_back({b.graph_size[g], g});
        } else if (b.graph_kind[g] == GCPU_GRAPH_PREFILL_FRESH || b.graph_kind[g] == GCPU_GRAPH_PREFILL_CONT) {
            CHECK(b.hybrid, "prefill graphs need hybrid mode");
            // pf_pad: the graph has P rows for prompts and P padding rows
            const uint32_t P = b.pf_pad ? b.graph_rows[g] / 2 : b.graph_rows[g];
            CHECK(!b.pf_pad || b.graph_rows[g] % 2 == 0, "prefill graph with padding rows: rows must be 2P");
            CHECK(b.graph_size[g] >= 1 && b.graph_size[g] <= b.max_tokens && P >= 1 && P <= b.max_rows &&
                  P <= b.max_logits && b.graph_size[g] % P == 0, "bad prefill graph");
            (b.graph_kind[g] == GCPU_GRAPH_PREFILL_FRESH ? pfv : pcv).push_back({b.graph_size[g] / P, g});
        } else if (b.graph_kind[g] == GCPU_GRAPH_DRAFT || b.graph_kind[g] == GCPU_GRAPH_CATCHUP) {
            // classified by classify_drafts / below
        } else if (b.graph_kind[g] == GCPU_GRAPH_VERIFY) {
            CHECK(b.graph_size[g] >= 1 && b.graph_size[g] <= b.max_tokens && b.graph_size[g] <= b.max_logits, "verify graph too large");
            CHECK(b.graph_rows[g] >= 1 && b.graph_rows[g] <= b.max_rows && b.graph_rows[g] <= b.graph_size[g], "verify graph rows out of range");
            ver.push_back({b.graph_size[g], g});
        } else CHECK(false, "unknown graph kind");
    }
    CHECK(!dec.empty(), "need at least one decode graph");
    for (uint32_t g = 0; g < GCPU_MAX_GRAPHS; ++g) d.cu_of[g] = NONE32;
    for (uint32_t g = 0; g < b.n_graphs; ++g) {                 // CATCHUP graph -> the DECODE / VERIFY graph it follows
        if (b.graph_kind[g] != GCPU_GRAPH_CATCHUP) continue;
        uint32_t g0 = NONE32;
        for (uint32_t h = 0; h < b.n_graphs; ++h)
            if ((b.graph_kind[h] == GCPU_GRAPH_DECODE || b.graph_kind[h] == GCPU_GRAPH_VERIFY) &&
                b.graph_size[h] == b.graph_size[g] && b.graph_rows[h] == b.graph_rows[g]) g0 = h;
        CHECK(g0 != NONE32 && d.cu_of[g0] == NONE32, "CATCHUP graph without its DECODE / VERIFY graph");
        d.cu_of[g0] = g;
    }
    d.hybrid = b.hybrid ? 1u : 0u;
    if (d.hybrid) {
        d.spec_states = hybrid_layout(d.b);
        d.pf_pad = b.pf_pad ? 1u : 0u;
        CHECK(!d.pf_pad || b.tp_size <= 1, "hybrid: prefill graphs with padding rows need tp 1");
        auto pf_real = [&](uint32_t g) { return d.pf_pad ? b.graph_rows[g] / 2 : b.graph_rows[g]; };
        auto by_rows = [&](const std::pair<uint32_t, uint32_t> &x, const std::pair<uint32_t, uint32_t> &y) {
            return x.first != y.first ? x.first < y.first : pf_real(x.second) != pf_real(y.second) ?
                   pf_real(x.second) < pf_real(y.second) : x.second < y.second;
        };
        std::sort(pfv.begin(), pfv.end(), by_rows); std::sort(pcv.begin(), pcv.end(), by_rows);
        auto has1 = [&](const std::vector<std::pair<uint32_t, uint32_t>> &v) {
            for (auto &x : v) if (x.first == 1 && pf_real(x.second) == 1) return true;
            return false;
        };
        CHECK(d.pf_pad ? !pfv.empty() && !pcv.empty() : has1(pfv) && has1(pcv),
              "hybrid: need PREFILL_FRESH and PREFILL_CONT graphs (exact rows: single-row graphs of size 1, prompts are "
              "split into exact sizes)");
        CHECK(b.nfg <= GCPU_MAX_FIXED, "hybrid: too many fixed cache groups");
        CHECK(d.spec_k == 0 || d.spec_k + 1 <= d.spec_states,
              "hybrid speculation: at most the adapter's spec_k drafts (its state blocks per request - 1)");
        CHECK(b.ngram_n <= MAX_NGRAM, "hybrid: n-gram context too long");
        CHECK(b.nblocks > 1 + b.nslots * d.b.fg_spb + b.max_blocks_per_seq, "hybrid: KV pool too small for the reserved state blocks");
        d.n_pf = pfv.size(); d.n_pc = pcv.size();
        for (size_t i = 0; i < pfv.size(); ++i) {
            d.pf_size[i] = pfv[i].first; d.pf_graph[i] = pfv[i].second; d.pf_rows[i] = pf_real(pfv[i].second);
        }
        for (size_t i = 0; i < pcv.size(); ++i) {
            d.pc_size[i] = pcv[i].first; d.pc_graph[i] = pcv[i].second; d.pc_rows[i] = pf_real(pcv[i].second);
        }
    } else CHECK(!mx.empty(), "need at least one mixed graph");
    std::sort(dec.begin(), dec.end()); std::sort(mx.begin(), mx.end());
    d.n_dec = dec.size(); d.n_mx = mx.size(); d.mx_rows_max = 0;
    for (size_t i = 0; i < dec.size(); ++i) { d.dec_size[i] = dec[i].first; d.dec_graph[i] = dec[i].second; }
    for (size_t i = 0; i < mx.size(); ++i) {
        d.mx_size[i] = mx[i].first; d.mx_graph[i] = mx[i].second; d.mx_rows[i] = b.graph_rows[mx[i].second];
        d.mx_rows_max = std::max(d.mx_rows_max, d.mx_rows[i]);
    }
    // the largest mixed graph must hold the largest row budget, so every chosen step fits some graph
    CHECK(mx.empty() || d.mx_rows[mx.size() - 1] == d.mx_rows_max, "largest mixed graph must have the most rows");
    std::sort(ver.begin(), ver.end());
    d.n_ver = d.spec_k ? ver.size() : 0;                         // VERIFY graphs are used only when speculating
    d.ver_rows_max = 0;
    for (size_t i = 0; i < ver.size(); ++i) {
        d.ver_size[i] = ver[i].first; d.ver_graph[i] = ver[i].second; d.ver_rows[i] = b.graph_rows[ver[i].second];
        d.ver_rows_max = std::max(d.ver_rows_max, d.ver_rows[i]);
        if (d.hybrid) {                                          // R rows x exactly (1 + cap) tokens
            CHECK(d.ver_size[i] % d.ver_rows[i] == 0 && d.ver_size[i] / d.ver_rows[i] >= 2 &&
                  d.ver_size[i] / d.ver_rows[i] <= d.spec_states, "hybrid verify graph: rows x (1 + drafts <= spec_k)");
            d.ver_cap[i] = d.ver_size[i] / d.ver_rows[i] - 1;
        } else {
            d.ver_cap[i] = 0;
            CHECK(i == 0 || d.ver_rows[i] >= d.ver_rows[i - 1], "verify graphs: rows must grow with size");
        }
    }

    // shared memory region: control block + one request ring and one token ring per client lane
    CHECK(b.nlanes >= 1 && b.nlanes <= GCPU_MAX_CLIENTS, "nlanes must be in [1, 64]");
    CHECK(b.req_cap >= 1, "req_cap must be >= 1");
    // room a lane's token ring must have to run or admit: what one iteration can publish into it at most
    // (rejected records, cancellations, one token per row of the step)
    d.lane_reserve = ADMIT_PER_ITER + b.nslots + b.max_logits + 8;   // one token per logits row of a step
    CHECK(b.tok_cap >= 2 * d.lane_reserve, "tok_cap too small for the lane reserve (>= 2 * (72 + nslots + max_logits))");
    d.req_rec_bytes = (sizeof(GcpuReq) + 4u * b.max_prompt + 63u) / 64u * 64u;   // keep 64-bit fields aligned
    const size_t page = 4096, req_off = page, tok_off = req_off + (size_t)b.nlanes * b.req_cap * d.req_rec_bytes;
    E->shm_bytes = ((tok_off + (size_t)b.nlanes * b.tok_cap * sizeof(GcpuTok)) + page - 1) / page * page;
    snprintf(E->name, sizeof E->name, "%s", shm_name);
    const char *cc_env = getenv("GCPU_CC_EXPLICIT");
    E->cc_explicit = (cc_env && atoi(cc_env) != 0);
    if (E->cc_explicit) {
        // Confidential Computing explicit-copy DMA mode: rings live ONLY in GPU HBM (zero cudaHostRegisterMapped!).
        size_t cur_stk = 0;
        cudaDeviceGetLimit(&cur_stk, cudaLimitStackSize);
        if (cur_stk < 4096) TRY(cudaDeviceSetLimit(cudaLimitStackSize, 4096));
        TRY(cudaMalloc(&E->d_shm, E->shm_bytes));
        TRY(cudaMemset(E->d_shm, 0, E->shm_bytes));
        GcpuCtrl hctrl{};
        hctrl.version = GCPU_ABI_VERSION; hctrl.req_cap = b.req_cap; hctrl.req_rec_bytes = d.req_rec_bytes;
        hctrl.tok_cap = b.tok_cap; hctrl.tok_rec_bytes = sizeof(GcpuTok); hctrl.req_off = req_off; hctrl.tok_off = tok_off;
        hctrl.max_prompt = b.max_prompt; hctrl.vocab = b.vocab_total; hctrl.max_model_len = b.max_model_len; hctrl.nslots = b.nslots;
        hctrl.block_size = b.block_size; hctrl.nblocks = b.nblocks; hctrl.prefix_cache = b.prefix_cache ? 1u : 0u;
        hctrl.nlanes = b.nlanes;
        for (int i = 0; i < GCPU_MAX_CLIENTS; ++i) hctrl.lane_in[i].tok_head = GCPU_CLIENT_OFF;
        hctrl.state = GCPU_STATE_BOOTING;
        hctrl.magic = GCPU_MAGIC;
        TRY(cudaMemcpy(E->d_shm, &hctrl, sizeof(hctrl), cudaMemcpyHostToDevice));
        d.ctrl = (GcpuCtrl *)E->d_shm; d.req_ring = E->d_shm + req_off; d.tok_ring = (GcpuTok *)(E->d_shm + tok_off);

        E->cc_buf_bytes = std::max<size_t>(d.req_rec_bytes + 64, (size_t)256 * sizeof(GcpuTok) + 64);
        TRY(cudaMalloc(&E->d_cc_lanes, sizeof(CoreCcLane) * b.nlanes));
        TRY(cudaMemset(E->d_cc_lanes, 0, sizeof(CoreCcLane) * b.nlanes));
        TRY(cudaMalloc(&E->d_cc_drbg, sizeof(NetRng)));
        TRY(cudaMalloc(&E->d_cc_in, E->cc_buf_bytes));
        TRY(cudaMalloc(&E->d_cc_out, E->cc_buf_bytes));
        TRY(cudaMalloc(&E->d_cc_pt, E->cc_buf_bytes));
        TRY(cudaMalloc(&E->d_cc_meta, 16));
        TRY(cudaStreamCreateWithFlags(&E->cc_stream, cudaStreamNonBlocking));
        uint8_t seed[32];
        int rfd = open("/dev/urandom", O_RDONLY);
        CHECK(rfd >= 0 && read(rfd, seed, 32) == 32, "urandom seed failed");
        close(rfd);
        TRY(cudaMemcpyAsync(E->d_cc_in, seed, 32, cudaMemcpyHostToDevice, E->cc_stream));
        k_core_cc_seed<<<1, 1, 0, E->cc_stream>>>(E->d_cc_drbg, E->d_cc_in);
        TRY(cudaMemsetAsync(E->d_cc_in, 0, 32, E->cc_stream));
        // Force-load CC gateway kernels BEFORE the resident graph starts (CUDA 12 lazy-load safety).
        k_core_cc_handshake<<<1, 1, 0, E->cc_stream>>>(nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr);
        k_core_cc_submit<<<1, 1, 0, E->cc_stream>>>(nullptr, nullptr, nullptr, 0, 0, 0, 0, nullptr, 0, nullptr, nullptr, nullptr);
        k_core_cc_poll<<<1, 1, 0, E->cc_stream>>>(nullptr, nullptr, nullptr, 0, 0, 0, 0, nullptr, nullptr, nullptr);
        k_core_cc_stop<<<1, 1, 0, E->cc_stream>>>(nullptr, nullptr, 0);
        k_core_cc_selftest<<<1, 1, 0, E->cc_stream>>>(nullptr);
        TRY(cudaStreamSynchronize(E->cc_stream));
        nc_zero(seed, 32);
    } else {
        const char *smode = getenv("GCPU_SHM_MODE");
        const mode_t mode = smode ? (mode_t)strtol(smode, nullptr, 8) : (mode_t)0600;   // not world-writable
        int fd = shm_open(shm_name, O_CREAT | O_RDWR | O_TRUNC, mode);
        CHECK(fd >= 0, "shm_open failed");
        CHECK(ftruncate(fd, E->shm_bytes) == 0, "ftruncate failed");
        E->shm = mmap(nullptr, E->shm_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        CHECK(E->shm != MAP_FAILED, "mmap failed");
        memset(E->shm, 0, E->shm_bytes);
        GcpuCtrl *c = (GcpuCtrl *)E->shm;
        c->version = GCPU_ABI_VERSION; c->req_cap = b.req_cap; c->req_rec_bytes = d.req_rec_bytes;
        c->tok_cap = b.tok_cap; c->tok_rec_bytes = sizeof(GcpuTok); c->req_off = req_off; c->tok_off = tok_off;
        c->max_prompt = b.max_prompt; c->vocab = b.vocab_total; c->max_model_len = b.max_model_len; c->nslots = b.nslots;
        c->block_size = b.block_size; c->nblocks = b.nblocks; c->prefix_cache = b.prefix_cache ? 1u : 0u;
        c->nlanes = b.nlanes;
        for (int i = 0; i < GCPU_MAX_CLIENTS; ++i) c->lane_in[i].tok_head = GCPU_CLIENT_OFF;
        c->state = GCPU_STATE_BOOTING;
        TRY(cudaHostRegister(E->shm, E->shm_bytes, cudaHostRegisterMapped | cudaHostRegisterPortable));
        uint8_t *dshm; TRY(cudaHostGetDevicePointer((void **)&dshm, E->shm, 0));
        d.ctrl = (GcpuCtrl *)dshm; d.req_ring = dshm + req_off; d.tok_ring = (GcpuTok *)(dshm + tok_off);
    }

    // engine state in device memory
    const uint32_t MB = b.max_blocks_per_seq, NB = b.nblocks;
    auto pow2 = [](uint64_t x) { uint64_t p = 1; while (p < x) p <<= 1; return p; };
    TRY(cudaMalloc(&d.slots, sizeof(Slot) * b.nslots)); TRY(cudaMemset(d.slots, 0, sizeof(Slot) * b.nslots));
    TRY(cudaMalloc(&d.hist, 4ull * b.nslots * b.max_model_len));
    TRY(cudaMemset(d.hist, 0, 4ull * b.nslots * b.max_model_len));   // a hybrid VERIFY row's placeholder drafts are read
                                                                     // from it before the slot wrote them: valid ids
    TRY(cudaMalloc(&d.slot_blocks, 4ull * b.nslots * MB));
    TRY(cudaMalloc(&d.free_blocks, 4ull * NB));
    // hybrid: blocks [1, 1 + nslots * fg_spb) are the slots' state blocks, then n_ck * nfg checkpoint pages; never
    // handed out
    d.n_ck = d.hybrid && b.prefix_cache && b.tp_size <= 1 && b.kv_pool && b.kv_page_bytes % 16 == 0 ?
             std::min(b.n_ckpt, (uint32_t)MAX_CK) : 0u;
    if (d.n_ck && b.nfg) {   // checkpoints take at most 1/8 of the KV pool (a large model has fewer, larger pages)
        const uint64_t slot_res = (uint64_t)b.nslots * d.b.fg_spb;
        const uint64_t avail = NB > 1 + slot_res + b.max_blocks_per_seq ? NB - 1 - slot_res - b.max_blocks_per_seq : 0;
        const uint32_t cap = (uint32_t)std::min<uint64_t>(avail / 8 / b.nfg, (uint64_t)MAX_CK);
        if (d.n_ck > cap) {
            fprintf(stderr, "gcpu: prompt cache: %u checkpoints (asked %u): at most 1/8 of the %u KV pages\n", cap, d.n_ck, NB);
            d.n_ck = cap;
        }
    }
    { const char *ct = getenv("GCPU_PROMPT_CACHE_TAIL"); d.ck_tail = d.n_ck && !(ct && ct[0] == '0') ? 1u : 0u; }
    { const char *sp = getenv("GCPU_PREFILL_SRPT"); d.srpt = sp && *sp ? (uint32_t)atoi(sp) : 0u; }
    {   // KV a chunk at a time (tokens); not for tensor parallel yet. A recurrent-state model's preempted request restarts
        // from its last prompt-cache checkpoint (its state is not in the cached KV blocks), as a preempted parked agent does
        const char *kc = getenv("GCPU_KV_CHUNK");
        const uint32_t v = kc && *kc ? (uint32_t)atoi(kc) : 0u;
        d.kv_chunk = v && b.tp_size <= 1 ? (v + b.block_size - 1) / b.block_size : 0u;
        if (v && !d.kv_chunk) fprintf(stderr, "gcpu: GCPU_KV_CHUNK ignored (tensor parallel)\n");
        else if (d.kv_chunk) fprintf(stderr, "gcpu: KV in chunks of %u blocks\n", d.kv_chunk);
    }
    { const char *sf = getenv("GCPU_SPEC_DEPTH"); d.spec_force = sf && *sf ? (uint32_t)atoi(sf) : 0u; }
    { const char *sr = getenv("GCPU_SPEC_REQ"); d.spec_req = sr && *sr ? (uint32_t)atoi(sr) : 1u; }
    { const char *sw = getenv("GCPU_SPEC_WINDOW"); d.spec_win = sw && *sw ? (float)atof(sw) : 16.0f; }
    {   // a later prompt that departs from this one before its end resumes from the last stride point before that
        const char *cs = getenv("GCPU_PROMPT_CACHE_STRIDE");
        const uint32_t v = cs && *cs ? (uint32_t)atoi(cs) : 16384u;
        d.ck_stride = d.n_ck && v >= b.block_size ? v / b.block_size * b.block_size : 0u;
    }
    CHECK(d.n_ck == 0 || b.nfg * 2u <= MAXCP, "prompt cache: too many state groups for one iteration's copies");
    d.ck_base = 1u + (d.hybrid ? b.nslots * d.b.fg_spb : 0u);
    const uint32_t reserved = d.hybrid ? b.nslots * d.b.fg_spb + d.n_ck * b.nfg : 0u;
    CHECK(reserved + 1 + b.max_blocks_per_seq < NB, d.hybrid ?
          "KV pool too small: one sequence of max_model_len, the trash block and the state and checkpoint blocks must fit" :
          "KV pool too small: it must hold more than one sequence of max_model_len (and the trash block)");
    const uint32_t nfree = NB - 1 - reserved;
    TRY(cudaMalloc(&d.ck_blk, 4ull * std::max(1u, d.n_ck) * MB));
    std::vector<uint32_t> fb(nfree);
    for (uint32_t i = 0; i < nfree; ++i) fb[i] = NB - 1 - i;   // pop order: 1 + reserved, ...
    TRY(cudaMemcpy(d.free_blocks, fb.data(), 4ull * fb.size(), cudaMemcpyHostToDevice));
    // prefix cache: per-block metadata, hash table (<= 1/8 live), LRU ring (room for one iteration's releases)
    d.prefix_cache = b.prefix_cache && (!d.hybrid || d.n_ck) ? 1u : 0u;   // hybrid: only with checkpoints (states)
    const uint64_t ht_cap = pow2(8ull * NB), lru_cap = pow2(2ull * ((uint64_t)b.nslots * MB + NB));
    d.ht_mask = (uint32_t)(ht_cap - 1); d.lru_mask = (uint32_t)(lru_cap - 1);
    TRY(cudaMalloc(&d.bk_ref, 4ull * NB)); TRY(cudaMemset(d.bk_ref, 0, 4ull * NB));
    TRY(cudaMalloc(&d.bk_gen, 4ull * NB)); TRY(cudaMemset(d.bk_gen, 0, 4ull * NB));
    for (uint32_t **p : {&d.bk_ht, &d.bk_parent, &d.bk_pgen, &d.bk_lru}) {
        TRY(cudaMalloc(p, 4ull * NB)); TRY(cudaMemset(*p, 0xFF, 4ull * NB));
    }
    TRY(cudaMalloc(&d.bk_tok, 4ull * NB * b.block_size));
    TRY(cudaMalloc(&d.bk_key, 8ull * NB));
    TRY(cudaMalloc(&d.ht_key, 8ull * ht_cap)); TRY(cudaMemset(d.ht_key, 0, 8ull * ht_cap));
    TRY(cudaMalloc(&d.ht_val, 4ull * ht_cap));
    TRY(cudaMalloc(&d.lru, 4ull * lru_cap));
    const uint64_t npos = (uint64_t)MB * b.block_size;
    std::vector<uint64_t> rp(npos);
    std::mt19937_64 rng(0x67637075u ^ (uint64_t)time(nullptr));   // R random per boot: no crafted collisions
    const uint64_t R = 2 + rng() % (MODP - 3);
    rp[0] = 1;
    for (uint64_t j = 1; j < npos; ++j) rp[j] = mulm(rp[j - 1], R);
    TRY(cudaMalloc(&d.rpow, 8ull * npos));
    TRY(cudaMemcpy(d.rpow, rp.data(), 8ull * npos, cudaMemcpyHostToDevice));
    const uint64_t scr = std::max<uint64_t>(MB, b.max_tokens / b.block_size + MAXB + 1);
    TRY(cudaMalloc(&d.scr64, 8ull * scr)); TRY(cudaMalloc(&d.scr32, 4ull * scr));
    State st{}; st.kv_top = nfree; st.acc_all = 0.6f; st.sel_last = 0xFFFFFFFFu;
    for (uint32_t j = 0; j < MAX_DRAFT; ++j) { st.pos_t[j] = 8.0f; st.pos_a[j] = 4.8f; }
    d.plan = 1;
    for (uint32_t g = 0; g < b.n_graphs; ++g) { st.gt[g] = b.graph_ns[g]; if (!b.graph_ns[g]) d.plan = 0; }
    for (uint32_t i = 0; i < d.n_dr; ++i) st.gt_dr[i] = b.graph_ns[d.dr_graph[i]];
    TRY(cudaMalloc(&d.st, sizeof(State))); TRY(cudaMemcpy(d.st, &st, sizeof st, cudaMemcpyHostToDevice));

    // the resident graph: WHILE { sample ; sched ; IF(g_i){ library graph i } ... }
    TRY(cudaGraphCreate(&E->graph, 0));
    TRY(cudaGraphConditionalHandleCreate(&d.loop_h, E->graph, 1, cudaGraphCondAssignDefault));
    cudaGraphNodeParams wp = {}; wp.type = cudaGraphNodeTypeConditional;
    wp.conditional.handle = d.loop_h; wp.conditional.type = cudaGraphCondTypeWhile; wp.conditional.size = 1;
    cudaGraphNode_t wn; TRY(GCPU_GRAPH_ADD_NODE(&wn, E->graph, nullptr, 0, &wp));
    cudaGraph_t body = wp.conditional.phGraph_out[0];
    const bool eagle = d.spec_method == GCPU_SPEC_EAGLE;
    const bool sw = want_switch(b.tp_size);
    d.sel = GraphSel{};
    if (sw) { const int rc = prep_switch(body, b, eagle ? b.spec_k : 0u, d.sel); if (rc) return rc; }
    else {
    for (uint32_t g = 0; g < b.n_graphs; ++g)   // a handle without a node makes cudaGraphInstantiate fail
        if (b.graph_kind[g] != GCPU_GRAPH_DRAFT && b.graph_kind[g] != GCPU_GRAPH_CATCHUP)
            TRY(cudaGraphConditionalHandleCreate(&d.if_h[g], body, 0, 0));
    if (eagle)
        for (uint32_t j = 0; j < b.spec_k; ++j)
            for (uint32_t g = 0; g < d.n_dr; ++g) TRY(cudaGraphConditionalHandleCreate(&d.dr_h[j][g], body, 0, 0));
    }
    {
        uint32_t ncu = 0;
        for (uint32_t g = 0; g < b.n_graphs; ++g) ncu += d.cu_of[g] != NONE32;
        CHECK(!ncu || (sw && eagle && b.c_ids), "CATCHUP graphs need the SWITCH loop, MTP drafts and c_ids");
        d.cu_after = ncu ? 1u : 0u;
    }
    TRY(cudaMalloc(&E->d_dev, sizeof(Dev)));
    TRY(cudaMemcpy(E->d_dev, &d, sizeof d, cudaMemcpyHostToDevice));
    void *args[] = {&E->d_dev};
    cudaKernelNodeParams kp = {};
    kp.func = (void *)sample_kernel; kp.gridDim = dim3(b.max_logits * SAMPLE_SPLIT); kp.blockDim = dim3(SAMPLE_THREADS); kp.kernelParams = args;
    cudaGraphNode_t sn; TRY(cudaGraphAddKernelNode(&sn, body, nullptr, 0, &kp));
    cudaGraphNode_t pre = sn;                                   // the scheduler waits for this node
    if (b.tp_size <= 1) {                                       // sample -> pick (the tokens of every logits row)
        kp.func = (void *)pick_kernel; kp.gridDim = dim3((b.max_logits + PICK_WARPS - 1) / PICK_WARPS);
        kp.blockDim = dim3(32 * PICK_WARPS);
        cudaGraphNode_t pn; TRY(cudaGraphAddKernelNode(&pn, body, &sn, 1, &kp));
        sn = pn; pre = pn;
    }
    if (d.cu_after) {                                           // sample -> successors -> CATCHUP graph -> sched
        kp.func = (void *)succ_kernel; kp.gridDim = dim3(1); kp.blockDim = dim3(256);
        cudaGraphNode_t un; TRY(cudaGraphAddKernelNode(&un, body, &sn, 1, &kp));
        const int rc = add_catchup_switch(body, b, &un, 1, d.sel, &pre); if (rc) return rc;
    }
    kp.func = (void *)sched_kernel; kp.gridDim = dim3(1); kp.blockDim = dim3(SCHED_THREADS);
    cudaGraphNode_t cn; TRY(cudaGraphAddKernelNode(&cn, body, &pre, 1, &kp));
    if (d.n_ck) {                                               // prompt cache: sched -> saves -> restores -> step
        static uint32_t ph0 = 0, ph1 = 1;
        void *ca0[] = {&E->d_dev, &ph0}, *ca1[] = {&E->d_dev, &ph1};
        cudaKernelNodeParams cp = {};
        cp.func = (void *)copy_kernel; cp.gridDim = dim3(216); cp.blockDim = dim3(256);
        cp.kernelParams = ca0;
        cudaGraphNode_t c0; TRY(cudaGraphAddKernelNode(&c0, body, &cn, 1, &cp));
        cp.kernelParams = ca1;
        TRY(cudaGraphAddKernelNode(&cn, body, &c0, 1, &cp));     // cn: the last node before the model step
    }
    cudaGraphNode_t before = cn;                                // the model step waits for this node
    if (eagle) {                                                // sched -> draft replays -> fill -> model step
        std::vector<cudaGraphNode_t> deps{cn};
        { const int rc = sw ? add_draft_switch_chain(body, b, d.dr_graph, d.n_dr, d.sel, deps)
                            : add_draft_chain(body, b, d.dr_graph, d.n_dr, d.dr_h, deps); if (rc) return rc; }
        kp.func = (void *)fill_kernel; kp.gridDim = dim3(1); kp.blockDim = dim3(MAXB);
        TRY(cudaGraphAddKernelNode(&before, body, deps.data(), deps.size(), &kp));
    }
    if (sw) { cudaGraphNode_t sn_; const int rc = add_step_switch(body, b, &before, 1, d.sel, &sn_); if (rc) return rc; }
    else
    for (uint32_t g = 0; g < b.n_graphs; ++g) {
        if (b.graph_kind[g] == GCPU_GRAPH_DRAFT || b.graph_kind[g] == GCPU_GRAPH_CATCHUP) continue;   // not steps
        cudaGraphNodeParams ip = {}; ip.type = cudaGraphNodeTypeConditional;
        ip.conditional.handle = d.if_h[g]; ip.conditional.type = cudaGraphCondTypeIf; ip.conditional.size = 1;
        cudaGraphNode_t in; TRY(GCPU_GRAPH_ADD_NODE(&in, body, &before, 1, &ip));
        cudaGraphNode_t child; TRY(cudaGraphAddChildGraphNode(&child, ip.conditional.phGraph_out[0], nullptr, 0, (cudaGraph_t)b.graphs[g]));
    }
    TRY(cudaStreamCreateWithFlags(&E->stream, cudaStreamNonBlocking));
    TRY(cudaGraphInstantiate(&E->exec, E->graph, 0));
    TRY(cudaGraphUpload(E->exec, E->stream));
    TRY(cudaStreamSynchronize(E->stream));
    *out = E;
    return 0;
}

extern "C" void *gcpu_engine_shm(void *e) { return ((Engine *)e)->shm; }
extern "C" void *gcpu_engine_dshm(void *e) { return ((Engine *)e)->d_shm; }

// Resident services (agentd): another library adds its persistent kernel as an independent root node of the resident
// graph (cudaGraph_t is a driver handle, valid across runtime instances), then the graph is instantiated again. One
// cudaGraphLaunch then starts the whole system, and every kernel in it is loaded at instantiation, before the loop runs.
extern "C" void *gcpu_engine_graph(void *e) { return ((Engine *)e)->follower ? nullptr : (void *)((Engine *)e)->graph; }
extern "C" int gcpu_engine_reinstantiate(void *e) {
    Engine *E = (Engine *)e;
    CHECK(!E->follower, "reinstantiate: only the leader's resident graph takes services");
    if (E->exec) { TRY(cudaGraphExecDestroy(E->exec)); E->exec = nullptr; }
    TRY(cudaGraphInstantiate(&E->exec, E->graph, 0));
    TRY(cudaGraphUpload(E->exec, E->stream));
    TRY(cudaStreamSynchronize(E->stream));
    return 0;
}
extern "C" size_t gcpu_engine_shm_bytes(void *e) { return ((Engine *)e)->shm_bytes; }

// The step switch's branch is unknown before a launch (a new exec, or a handle set outside the loop): the first
// iteration sets it.
// In the launch stream, so the loop's first iteration sees it (a cudaMemcpy from host memory may return before its
// DMA lands, and the launch stream does not wait for the legacy stream).
static cudaError_t reset_sel(Engine *E) {
    return cudaMemsetAsync((uint8_t *)E->h.st + offsetof(State, sel_last), 0xFF, sizeof(uint32_t), E->stream);
}
extern "C" int gcpu_engine_launch(void *e) {
    Engine *E = (Engine *)e;
    if (E->follower) { TRY(cudaGraphLaunch(E->exec, E->stream)); return 0; }
    if (E->cc_explicit) {
        uint32_t running = GCPU_STATE_RUNNING;
        TRY(cudaMemcpyAsync((uint8_t *)E->d_shm + offsetof(GcpuCtrl, state), &running, 4,
                            cudaMemcpyHostToDevice, E->cc_stream));
        TRY(cudaStreamSynchronize(E->cc_stream));
        TRY(reset_sel(E));
        TRY(cudaGraphLaunch(E->exec, E->stream));
        return 0;
    }
    TRY(reset_sel(E));
    ((GcpuCtrl *)E->shm)->magic = GCPU_MAGIC;
    __sync_synchronize();
    TRY(cudaGraphLaunch(E->exec, E->stream));
    ((volatile GcpuCtrl *)E->shm)->state = GCPU_STATE_RUNNING;
    return 0;
}

// ---- Confidential Computing explicit-DMA + X25519/ChaCha20-Poly1305 lane C API ----

extern "C" int gcpu_engine_cc_enabled(void *e) {
    return (e && ((Engine *)e)->cc_explicit) ? 1 : 0;
}

extern "C" int gcpu_cc_selftest(void *e) {
    Engine *E = (Engine *)e;
    if (!E || !E->cc_explicit) return -1;
    uint32_t ok = 1;
    k_core_cc_selftest<<<1, 1, 0, E->cc_stream>>>(E->d_cc_meta);
    TRY(cudaMemcpyAsync(&ok, E->d_cc_meta, 4, cudaMemcpyDeviceToHost, E->cc_stream));
    TRY(cudaStreamSynchronize(E->cc_stream));
    return (int)ok;
}

extern "C" int gcpu_cc_handshake(void *e, uint32_t lane, const uint8_t client_pub32[32],
                                 uint8_t gpu_pub32[32], uint8_t salt16[16]) {
    Engine *E = (Engine *)e;
    if (!E || !E->cc_explicit || lane >= E->h.b.nlanes) return -1;
    uint8_t out48[48]; uint32_t st = 1;
    TRY(cudaMemcpyAsync(E->d_cc_in, client_pub32, 32, cudaMemcpyHostToDevice, E->cc_stream));
    k_core_cc_handshake<<<1, 1, 0, E->cc_stream>>>(E->d_cc_lanes, E->h.ctrl, E->d_cc_drbg, lane,
                                                    E->d_cc_in, E->d_cc_out, E->d_cc_meta);
    TRY(cudaMemcpyAsync(out48, E->d_cc_out, 48, cudaMemcpyDeviceToHost, E->cc_stream));
    TRY(cudaMemcpyAsync(&st, E->d_cc_meta, 4, cudaMemcpyDeviceToHost, E->cc_stream));
    TRY(cudaStreamSynchronize(E->cc_stream));
    if (st != 0) return -(int)st;
    memcpy(gpu_pub32, out48, 32);
    memcpy(salt16, out48 + 32, 16);
    return 0;
}

extern "C" int gcpu_cc_submit_sealed(void *e, uint32_t lane, uint64_t seq, const uint8_t *ct, uint32_t ct_len,
                                     const uint8_t tag16[16]) {
    Engine *E = (Engine *)e;
    if (!E || !E->cc_explicit || lane >= E->h.b.nlanes || ct_len + 16 > E->cc_buf_bytes) return -1;
    uint32_t st = 1;
    TRY(cudaMemcpyAsync(E->d_cc_in, ct, ct_len, cudaMemcpyHostToDevice, E->cc_stream));
    TRY(cudaMemcpyAsync(E->d_cc_in + ct_len, tag16, 16, cudaMemcpyHostToDevice, E->cc_stream));
    k_core_cc_submit<<<1, 1, 0, E->cc_stream>>>(E->d_cc_lanes, E->h.ctrl, (uint8_t *)E->h.req_ring, E->h.b.req_cap,
                                                 E->h.req_rec_bytes, lane, seq, E->d_cc_in, ct_len, E->d_cc_in + ct_len,
                                                 E->d_cc_pt, E->d_cc_meta);
    TRY(cudaMemcpyAsync(&st, E->d_cc_meta, 4, cudaMemcpyDeviceToHost, E->cc_stream));
    TRY(cudaStreamSynchronize(E->cc_stream));
    return -(int)st;
}

extern "C" int gcpu_cc_poll_sealed(void *e, uint32_t lane, uint64_t seq, uint8_t *ct_out, uint32_t max_toks,
                                   uint32_t *n_toks_out, uint8_t tag16_out[16]) {
    Engine *E = (Engine *)e;
    if (!E || !E->cc_explicit || lane >= E->h.b.nlanes) return -1;
    const uint32_t cap_toks = (uint32_t)((E->cc_buf_bytes - 16) / sizeof(GcpuTok));
    if (max_toks > cap_toks) max_toks = cap_toks;
    uint32_t meta[2] = {1, 0};
    k_core_cc_poll<<<1, 1, 0, E->cc_stream>>>(E->d_cc_lanes, E->h.ctrl, E->h.tok_ring, E->h.b.tok_cap,
                                               lane, seq, max_toks, E->d_cc_pt, E->d_cc_out, E->d_cc_meta);
    TRY(cudaMemcpyAsync(meta, E->d_cc_meta, 8, cudaMemcpyDeviceToHost, E->cc_stream));
    TRY(cudaStreamSynchronize(E->cc_stream));
    if (meta[0] != 0) return -(int)meta[0];
    const uint32_t n = meta[1];
    if (n_toks_out) *n_toks_out = n;
    if (n > 0) {
        const uint32_t nb = n * (uint32_t)sizeof(GcpuTok);
        TRY(cudaMemcpyAsync(ct_out, E->d_cc_out, nb, cudaMemcpyDeviceToHost, E->cc_stream));
        TRY(cudaMemcpyAsync(tag16_out, E->d_cc_out + nb, 16, cudaMemcpyDeviceToHost, E->cc_stream));
        TRY(cudaStreamSynchronize(E->cc_stream));
    }
    return 0;
}

extern "C" int gcpu_cc_stop(void *e) {
    Engine *E = (Engine *)e;
    if (!E || !E->cc_explicit) return -1;
    k_core_cc_stop<<<1, 1, 0, E->cc_stream>>>(E->h.ctrl, E->d_cc_lanes, E->h.b.nlanes);
    TRY(cudaStreamSynchronize(E->cc_stream));
    return 0;
}

// tensor parallel: rank 0's plan as a CUDA IPC handle (64 bytes) for the other ranks
extern "C" int gcpu_engine_plan_ipc(void *e, void *out) {
    Engine *E = (Engine *)e;
    CHECK(E->plan_mem, "no plan: not a tensor-parallel rank 0");
    cudaIpcMemHandle_t h; TRY(cudaIpcGetMemHandle(&h, E->plan_mem));
    memcpy(out, &h, sizeof h);
    return (int)sizeof h;
}

// tensor parallel, rank > 0: WHILE { follow_kernel ; IF(g_i){ graph i } ... } around this rank's graph shards
extern "C" int gcpu_follower_create(const GcpuBoot *bp, const void *plan_handle, void **out) {
    const GcpuBoot &b = *bp;
    CHECK(b.tp_size >= 2 && b.tp_size <= 8 && b.tp_rank >= 1 && b.tp_rank < b.tp_size, "follower needs tp_rank in [1, tp_size)");
    CHECK(b.n_graphs >= 1 && b.n_graphs <= GCPU_MAX_GRAPHS, "n_graphs out of range");
    CHECK(b.max_rows >= 1 && b.max_rows <= MAXB, "max_rows must be in [1, 256]");
    CHECK(b.max_logits >= b.max_rows && b.max_logits <= MAXLOG, "max_logits must be in [max_rows, 1024]");
    for (uint32_t g = 0; g < b.n_graphs; ++g) CHECK(b.graphs[g], "null graph");
    Engine *E = new Engine{};
    E->follower = true;
    cudaIpcMemHandle_t h; memcpy(&h, plan_handle, sizeof h);
    TRY(cudaIpcOpenMemHandle(&E->peer, h, cudaIpcMemLazyEnablePeerAccess));
    FDev f{};
    f.b = b; f.plan = (const GcpuPlan *)E->peer; f.pl = plan_arrays(E->peer, b);
    if (b.hybrid) hybrid_layout(f.b);
    f.parts = (TpParts *)((uint8_t *)E->peer + plan_parts_off(b));
    TRY(cudaMalloc(&E->fst, sizeof(FState))); TRY(cudaMemset(E->fst, 0, sizeof(FState)));
    f.fs = (FState *)E->fst;
    TRY(cudaGraphCreate(&E->graph, 0));
    TRY(cudaGraphConditionalHandleCreate(&f.loop_h, E->graph, 1, cudaGraphCondAssignDefault));
    cudaGraphNodeParams wp = {}; wp.type = cudaGraphNodeTypeConditional;
    wp.conditional.handle = f.loop_h; wp.conditional.type = cudaGraphCondTypeWhile; wp.conditional.size = 1;
    cudaGraphNode_t wn; TRY(GCPU_GRAPH_ADD_NODE(&wn, E->graph, nullptr, 0, &wp));
    cudaGraph_t body = wp.conditional.phGraph_out[0];
    const bool sw = want_switch(b.tp_size);
    uint32_t dr_size[GCPU_MAX_GRAPHS], dr_graph[GCPU_MAX_GRAPHS];
    { const int rc = classify_drafts(b, dr_size, dr_graph, &f.n_dr); if (rc) return rc; }
    const bool eagle = b.spec_method == GCPU_SPEC_EAGLE;
    if (!eagle) f.n_dr = 0;
    f.sel = GraphSel{};
    if (sw) { const int rc = prep_switch(body, b, eagle ? b.spec_k : 0u, f.sel); if (rc) return rc; }
    else {
    for (uint32_t g = 0; g < b.n_graphs; ++g)
        if (b.graph_kind[g] != GCPU_GRAPH_DRAFT && b.graph_kind[g] != GCPU_GRAPH_CATCHUP)
            TRY(cudaGraphConditionalHandleCreate(&f.if_h[g], body, 0, 0));
    for (uint32_t j = 0; j < (eagle ? b.spec_k : 0u); ++j)
        for (uint32_t g = 0; g < f.n_dr; ++g) TRY(cudaGraphConditionalHandleCreate(&f.dr_h[j][g], body, 0, 0));
    }
    TRY(cudaMalloc(&E->d_fdev, sizeof(FDev)));
    TRY(cudaMemcpy(E->d_fdev, &f, sizeof f, cudaMemcpyHostToDevice));
    void *args[] = {&E->d_fdev};
    cudaKernelNodeParams kp = {};
    kp.func = (void *)follow_kernel; kp.gridDim = dim3(1); kp.blockDim = dim3(FOLLOW_THREADS); kp.kernelParams = args;
    cudaGraphNode_t fn; TRY(cudaGraphAddKernelNode(&fn, body, nullptr, 0, &kp));
    if (eagle) {                                                // follow -> draft replays -> fill -> model step
        std::vector<cudaGraphNode_t> deps{fn};
        { const int rc = sw ? add_draft_switch_chain(body, b, dr_graph, f.n_dr, f.sel, deps)
                            : add_draft_chain(body, b, dr_graph, f.n_dr, f.dr_h, deps); if (rc) return rc; }
        kp.func = (void *)ffill_kernel; kp.gridDim = dim3(1); kp.blockDim = dim3(MAXB);
        TRY(cudaGraphAddKernelNode(&fn, body, deps.data(), deps.size(), &kp));
    }
    std::vector<cudaGraphNode_t> ifs;
    if (sw) { cudaGraphNode_t sn_; const int rc = add_step_switch(body, b, &fn, 1, f.sel, &sn_); if (rc) return rc; ifs.push_back(sn_); }
    for (uint32_t g = 0; g < (sw ? 0u : b.n_graphs); ++g) {
        if (b.graph_kind[g] == GCPU_GRAPH_DRAFT || b.graph_kind[g] == GCPU_GRAPH_CATCHUP) continue;
        cudaGraphNodeParams ip = {}; ip.type = cudaGraphNodeTypeConditional;
        ip.conditional.handle = f.if_h[g]; ip.conditional.type = cudaGraphCondTypeIf; ip.conditional.size = 1;
        cudaGraphNode_t in; TRY(GCPU_GRAPH_ADD_NODE(&in, body, &fn, 1, &ip));
        ifs.push_back(in);
        cudaGraphNode_t child; TRY(cudaGraphAddChildGraphNode(&child, ip.conditional.phGraph_out[0], nullptr, 0, (cudaGraph_t)b.graphs[g]));
    }
    kp.func = (void *)fsample_kernel; kp.gridDim = dim3(b.max_logits * SAMPLE_SPLIT); kp.blockDim = dim3(SAMPLE_THREADS);
    cudaGraphNode_t sn; TRY(cudaGraphAddKernelNode(&sn, body, ifs.data(), ifs.size(), &kp));
    kp.func = (void *)fdone_kernel; kp.gridDim = dim3(1); kp.blockDim = dim3(32);
    cudaGraphNode_t dn; TRY(cudaGraphAddKernelNode(&dn, body, &sn, 1, &kp));
    TRY(cudaStreamCreateWithFlags(&E->stream, cudaStreamNonBlocking));
    TRY(cudaGraphInstantiate(&E->exec, E->graph, 0));
    TRY(cudaGraphUpload(E->exec, E->stream));
    TRY(cudaStreamSynchronize(E->stream));
    *out = E;
    return 0;
}

// follower counters: plans consumed, model steps run, plans skipped (call after the loop has stopped)
extern "C" int gcpu_follower_stats(void *e, uint64_t *out) {
    Engine *E = (Engine *)e;
    CHECK(E->follower, "not a follower");
    TRY(cudaMemcpy(out, E->fst, 3 * sizeof(uint64_t), cudaMemcpyDeviceToHost));   // FState's first 3 fields
    return 3;
}
// debug_step mode: one iteration of the loop, launched and synchronized from the host; info: op, graph, rows,
// tokens, rows listed (n), iterations, then per row (slot, tokens, first position, kv)
extern "C" int gcpu_engine_debug_step(void *e, uint32_t *info) {
    Engine *E = (Engine *)e;
    cudaError_t rc = cudaGraphLaunch(E->exec, E->stream);
    if (rc == cudaSuccess) rc = cudaStreamSynchronize(E->stream);
    if (rc != cudaSuccess) { snprintf(g_err, sizeof g_err, "debug step: %s", cudaGetErrorString(rc)); return (int)rc; }
    State st; Dev dv;
    if (cudaMemcpy(&st, E->h.st, sizeof st, cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
    (void)dv;
    // op was reset by this iteration's bookkeeping; report the step this iteration launched
    info[0] = st.op; info[1] = st.graph; info[2] = st.nrows; info[3] = st.ntok;
    info[4] = st.nrows < 12 ? st.nrows : 12; info[5] = (uint32_t)st.iters;
    for (uint32_t r = 0; r < info[4]; ++r) {
        Slot sl; cudaMemcpy(&sl, E->h.slots + st.rows[r], sizeof sl, cudaMemcpyDeviceToHost);
        info[8 + 4 * r] = st.rows[r]; info[9 + 4 * r] = st.row_n[r]; info[10 + 4 * r] = st.row_p0[r]; info[11 + 4 * r] = sl.kv;
    }
    return 0;
}

extern "C" int gcpu_engine_query(void *e) { return (int)cudaStreamQuery(((Engine *)e)->stream); }
extern "C" int gcpu_engine_sync(void *e) { TRY(cudaStreamSynchronize(((Engine *)e)->stream)); return 0; }
extern "C" void gcpu_engine_destroy(void *e, int unlink_shm) {
    Engine *E = (Engine *)e;
    if (E->exec) cudaGraphExecDestroy(E->exec);
    if (E->graph) cudaGraphDestroy(E->graph);
    if (E->cc_explicit) {
        if (E->cc_stream) cudaStreamDestroy(E->cc_stream);
        if (E->d_shm) cudaFree(E->d_shm);
        if (E->d_cc_lanes) cudaFree(E->d_cc_lanes);
        if (E->d_cc_drbg) cudaFree(E->d_cc_drbg);
        if (E->d_cc_in) cudaFree(E->d_cc_in);
        if (E->d_cc_out) cudaFree(E->d_cc_out);
        if (E->d_cc_pt) cudaFree(E->d_cc_pt);
        if (E->d_cc_meta) cudaFree(E->d_cc_meta);
    } else {
        if (E->shm) { cudaHostUnregister(E->shm); munmap(E->shm, E->shm_bytes); }
        if (unlink_shm && !E->follower) shm_unlink(E->name);
    }
    if (E->peer) cudaIpcCloseMemHandle(E->peer);
    if (E->plan_mem) cudaFree(E->plan_mem);
    if (E->parts_mem) cudaFree(E->parts_mem);
    delete E;
}

#include <cstddef>
extern "C" int gcpu_ctrl_offsets(uint32_t *o) {   // for the Python mirror test
    o[0] = offsetof(GcpuCtrl, lane_in); o[1] = offsetof(GcpuCtrl, lane_out); o[2] = offsetof(GcpuCtrl, stop);
    o[3] = offsetof(GcpuCtrl, nlanes); o[4] = sizeof(GcpuCtrl); o[5] = offsetof(GcpuCtrl, heartbeat);
    o[6] = offsetof(GcpuCtrl, state); o[7] = offsetof(GcpuCtrl, stat); o[8] = offsetof(GcpuCtrl, nblocks);
    o[9] = offsetof(GcpuCtrl, lane_locked);
    return 10;
}
