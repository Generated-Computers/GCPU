// gcpu-core ABI: the only contract between clients, the boot process and the GPU-resident engine.
//
// One shared-memory region (/dev/shm/<name>), mapped by local clients with plain mmap, by the GPU as mapped
// pinned host memory, and (optionally) registered with an RDMA NIC so remote clients reach it with one-sided
// RDMA WRITE/READ (gcpu_rdma): no CPU of the server runs per request or per token in either case.
//
//   [ GcpuCtrl (4 KiB) ][ request rings: nlanes x req_cap x req_rec_bytes ][ token rings: nlanes x tok_cap x GcpuTok ]
//
// Each client owns one lane: a request ring it alone writes (single producer, so no locks or atomics, which
// one-sided RDMA could not provide) and a token ring only its requests' tokens go to. The client appends a
// request record and then bumps lane_in[c].req_tail; the GPU consumes it (lane_out[c].req_head). The GPU appends
// token records and then bumps lane_out[c].tok_tail; the client advances lane_in[c].tok_head (backpressure: a
// lane whose ring is nearly full stops running and admitting, other lanes are unaffected). Every record carries
// its ring index (lap tag) and a checksum, so a record whose bytes land late or out of order (RDMA, PCIe) is
// waited for rather than misread.
//
// Agents: a request submitted with GCPU_REQF_PARK keeps its slot and KV cache when its turn ends (a stop token
// such as a tool-call end, or max_new); its last token record carries GCPU_TOK_PARKED. A RESUME record appends
// tokens (e.g. a tool result) to the request's context and starts the next turn. CANCEL ends a request in any
// state (running, waiting or parked) and frees its KV; it always answers with a CANCELLED|FINAL record.
#pragma once
#include <stddef.h>
#include <stdint.h>

#define GCPU_MAGIC 0x55504347u      /* 'GCPU' */
#define GCPU_ABI_VERSION 7u
#define GCPU_MAX_FIXED 64        /* hybrid models: cache groups with one block per request */
#define GCPU_REQ_MAGIC 0x51455247u  /* 'GREQ' */
#define GCPU_MAX_CLIENTS 64     /* lanes */
#define GCPU_MAX_EOS 8
#define GCPU_MAX_GRAPHS 320
#define GCPU_CLIENT_OFF 0xFFFFFFFFFFFFFFFFull

enum { GCPU_REQ_SUBMIT = 1, GCPU_REQ_CANCEL = 2, GCPU_REQ_RESUME = 3 };
enum { GCPU_REQF_PARK = 1u };       /* keep slot + KV when the turn ends; continue with RESUME */
enum {
    GCPU_TOK_FINAL = 1u,      /* last record of this turn (or of the request) */
    GCPU_TOK_EOS = 2u,        /* token is one of the request's stop tokens */
    GCPU_TOK_LENGTH = 4u,     /* max_new reached (or the context is full) */
    GCPU_TOK_CANCELLED = 8u,  /* request cancelled (token field invalid) */
    GCPU_TOK_REJECTED = 16u,  /* record rejected (token field = reason); a rejected RESUME leaves the request parked */
    GCPU_TOK_PARKED = 32u,    /* the turn ended and the request is parked, awaiting RESUME or CANCEL */
};
enum {
    GCPU_REJECT_BAD_RECORD = 1, GCPU_REJECT_TOO_LONG = 2, GCPU_REJECT_NO_CAPACITY = 3,
    GCPU_REJECT_NOT_PARKED = 4,   /* RESUME for a request that is not parked */
    GCPU_REJECT_DUPLICATE = 5,    /* SUBMIT with the id of a live request */
    GCPU_REJECT_LANE_CLOSED = 6,  /* SUBMIT/RESUME left in the ring of a lane whose client has gone */
};
enum { GCPU_STATE_BOOTING = 0, GCPU_STATE_RUNNING = 1, GCPU_STATE_STOPPED = 2 };
/* Graph kinds. DECODE(size B): B rows of one token each. MIXED(size T, rows R): up to T tokens packed varlen into
 * up to R rows (decode rows first, then prefill chunks of one or more requests), like vLLM's chunked prefill.
 * Both produce one logits row per row. VERIFY(size T, rows R): like MIXED, but logits for every one of the T tokens
 * (speculative decoding: a row is the last token plus its draft tokens). */
enum { GCPU_GRAPH_DECODE = 1, GCPU_GRAPH_MIXED = 2, GCPU_GRAPH_VERIFY = 3,
       GCPU_GRAPH_DRAFT = 4, /* EAGLE-3: one draft replay for `size` rows (it advances the draft state in place) */
       /* hybrid state-space models: one row of exactly `size` tokens, starting a sequence (no prior recurrent state)
        * or continuing one */
       GCPU_GRAPH_PREFILL_FRESH = 5, GCPU_GRAPH_PREFILL_CONT = 6,
       /* MTP: the draft head over a DECODE or VERIFY step's tokens (same size and rows as that graph, in its input
        * layout), after sampling, with each token's sampled successor from c_ids: the head's KV for every position, and
        * its greedy token and hidden state at every token (cu_tok), so the next step needs no replay for first drafts */
       GCPU_GRAPH_CATCHUP = 7 };
enum { GCPU_SPEC_NONE = 0, GCPU_SPEC_NGRAM = 1, GCPU_SPEC_EAGLE = 2 };
enum {  /* GcpuCtrl.stat[] */
    GCPU_STAT_ITERS, GCPU_STAT_IDLE_ITERS, GCPU_STAT_DECODE_STEPS, GCPU_STAT_DECODE_ROWS, GCPU_STAT_DECODE_PAD_ROWS,
    GCPU_STAT_MIXED_STEPS, GCPU_STAT_PREFILL_TOKENS, GCPU_STAT_MIXED_PAD_TOKENS, GCPU_STAT_ADMITTED,
    GCPU_STAT_FINISHED, GCPU_STAT_REJECTED, GCPU_STAT_CANCELLED, GCPU_STAT_KV_FREE_BLOCKS, GCPU_STAT_ACTIVE,
    GCPU_STAT_BACKPRESSURE_WAITS,   /* iterations a full lane token ring held runnable rows back */ GCPU_STAT_GPU_NS, GCPU_STAT_MIXED_DECODE_ROWS, GCPU_STAT_MIXED_PREFILL_ROWS,
    GCPU_STAT_SCHED_BUSY_NS,  /* sched_kernel time in iterations that launch a model step */
    GCPU_STAT_SAMPLE_NS,      /* sample kernel start -> sched kernel start, same iterations */
    GCPU_STAT_PH_BOOK_NS, GCPU_STAT_PH_ADMIT_NS, GCPU_STAT_PH_CHOOSE_NS, GCPU_STAT_PH_WRITE_NS,  /* sched phases */
    /* agents and the prefix cache (ABI v3) */
    GCPU_STAT_RESUMED, GCPU_STAT_PARKED,            /* RESUME records accepted; parked requests now (gauge) */
    GCPU_STAT_WAITING,                              /* requests waiting for KV blocks now (gauge) */
    GCPU_STAT_KV_CACHED_BLOCKS,                     /* cached blocks no request holds (evictable, gauge) */
    GCPU_STAT_PREFIX_QUERY_TOKENS, GCPU_STAT_PREFIX_HIT_TOKENS,   /* prompt tokens looked up / found cached */
    GCPU_STAT_CACHE_INSERTS, GCPU_STAT_CACHE_DEDUPS, GCPU_STAT_CACHE_EVICTIONS, GCPU_STAT_PREEMPTIONS,
    GCPU_STAT_DEADLINE_MISSES,                      /* first token of a turn published after its deadline */
    GCPU_STAT_PH_CACHE_NS,                          /* sched time spent on cache inserts + allocation */
    GCPU_STAT_COALESCE_HOLDS,                       /* iterations a fresh prefill waited for more arrivals */
    GCPU_STAT_PLANNED_STEPS,                        /* steps that took only the shortest part of a burst */
    GCPU_STAT_PAD_FILL_TOKENS,                      /* prompt tokens computed in a planned step's padding */
    GCPU_STAT_RECORD_WAITS,                         /* times a lane's next record was not complete yet */
    /* speculative decoding and tensor parallel (ABI v5) */
    GCPU_STAT_VERIFY_STEPS, GCPU_STAT_DRAFT_TOKENS, GCPU_STAT_ACCEPTED_TOKENS,   /* drafts proposed / accepted */
    GCPU_STAT_TP_WAIT_NS,                           /* rank 0 waiting for the other ranks' sampling results */
    GCPU_STAT_STEP_NS, GCPU_STAT_DRAFT_NS,          /* sched end -> next sample start; EAGLE: sched end -> fill */
    GCPU_STAT_VERIFY_CAP_SUM, GCPU_STAT_VERIFY_ROOM_CLAMPS,   /* drafts per row of each VERIFY step, summed; steps whose
                                                    depth a row's output limit (max_new) or the context kept below spec_k */
    GCPU_STAT_VERIFY_NODRAFT_ROWS,                  /* VERIFY rows with fewer real drafts than the step's depth */
    /* draft position j = 0..7 of VERIFY rows: tried (all before it accepted), and accepted */
    GCPU_STAT_POS_TRIED = 49, GCPU_STAT_POS_ACC = 57,
    GCPU_STAT_PH_DECIDE_NS = 65,                    /* sched: thread 0's choice of the step (part of ph_choose) */
    GCPU_STAT_PH_SEL_NS = 66,                       /* sched: setting the loop's graph switches (part of ph_choose) */
    GCPU_NSTAT = 67
};

typedef struct {               /* client-written, one per lane */
    uint64_t req_tail;         /* request records published in this lane's ring */
    uint64_t tok_head;         /* token records consumed from this lane's ring, or GCPU_CLIENT_OFF (lane free) */
} GcpuLaneIn;
typedef struct {               /* GPU-written, one per lane */
    uint64_t req_head;         /* request records consumed */
    uint64_t tok_tail;         /* token records published */
} GcpuLaneOut;

typedef struct {
    /* geometry: written once by the boot process before the engine starts (req_cap, tok_cap: per lane) */
    uint32_t magic, version, req_cap, req_rec_bytes;
    uint32_t tok_cap, tok_rec_bytes, req_off, tok_off;
    uint32_t max_prompt, vocab, max_model_len, nslots;
    uint32_t block_size, nblocks, prefix_cache, nlanes;
    /* client-written */
    uint32_t stop, pad1;
    uint64_t lane_locked;      /* bit c: lane c's client holds an OFD lock on byte c of the region file, so a client
                                  that finds the lock free knows it died and frees the lane (gcpu_core.abi.claim_lane).
                                  Clients that do not lock (agentd, gcpu-rdma) leave their bit 0. The engine ignores it. */
    uint32_t pad1b[12];
    GcpuLaneIn lane_in[GCPU_MAX_CLIENTS];
    /* GPU-written */
    GcpuLaneOut lane_out[GCPU_MAX_CLIENTS];
    uint64_t heartbeat;                                       /* resident loop iterations */
    uint32_t state, pad2;
    uint64_t stat[GCPU_NSTAT];
} GcpuCtrl;

/* Request record header (128 bytes), followed by max_prompt uint32 tokens.
 * SUBMIT: tokens = the prompt (>= 1). RESUME: tokens appended to the parked request's context (>= 0), and the
 * sampling/stop/priority/deadline fields of the new turn. CANCEL: no tokens. */
typedef struct {
    uint32_t magic, type;
    uint64_t req_id;
    uint64_t seq;            /* ring index of this record (lap tag) */
    uint32_t n_tokens, max_new;
    float temperature;       /* 0 = greedy; >0 = exact categorical sampling (Gumbel-max) */
    uint32_t seed, n_eos, priority;   /* priority: higher runs first (admission, KV, prefill budget) */
    uint32_t eos[GCPU_MAX_EOS];       /* stop tokens: EOS, tool-call end, ... */
    uint32_t flags;          /* GCPU_REQF_* */
    uint32_t deadline_us;    /* first token wanted within this many us of the record's arrival (0 = none) */
    uint32_t ckpt;           /* SUBMIT, hybrid prompt cache: checkpoint the recurrent state after this many prompt
                                tokens (rounded down to a KV block), e.g. the shared system + tools prefix; 0 = none */
    uint32_t top_kp;         /* packed sampling filter (0 = full vocab): low 16 bits = top_k (0 = off, 1..64);
                                high 16 bits = top_p_q16 (0 or 65535 = off/1.0, else top_p = q16 / 65535.0f) */
    uint32_t check;          /* gcpu_check over words [0, 24) and the tokens */
    uint32_t pad[7];
} GcpuReq;

/* Token record (32 bytes). */
typedef struct {
    uint64_t seq;            /* token-ring index (lap tag) */
    uint64_t req_id;
    uint32_t index;          /* position of this token in the current turn's output */
    uint32_t token;
    uint32_t flags;
    uint32_t check;          /* gcpu_mix32 over (seq lo, req_id lo, index, token, flags) */
} GcpuTok;

#define GCPU_REQ_CHECK_WORDS 24
#define GCPU_TOP_K_MAX 64u
#define GCPU_PACK_TOPKP(k, p_q16) (((uint32_t)(k) & 0xFFFFu) | (((uint32_t)(p_q16) & 0xFFFFu) << 16))

/* Boot-time description of the engine and of the library's model ABI (device pointers). */
typedef struct {
    uint32_t nslots, nblocks, block_size, max_blocks_per_seq;
    uint32_t max_model_len, max_prompt, req_cap, tok_cap;
    uint32_t vocab, logits_stride, max_tokens, max_rows;
    uint32_t idle_poll_us, n_graphs, prefix_cache, coalesce_us;   /* coalesce_us: see sched_kernel phase 3 */
    uint32_t nlanes, record_wait_us;        /* client lanes; how long an incomplete record is waited for */
    uint32_t tp_size, tp_rank;              /* tensor parallel: rank 0 schedules, ranks > 0 follow its plan */
    uint32_t max_logits;                    /* logits rows of the largest graph (VERIFY: one per token) */
    uint32_t vocab_offset, vocab_total;     /* this rank's logits columns are tokens [offset, offset + vocab) */
    uint32_t spec_k, spec_nmin, spec_nmax;  /* n-gram speculation: up to k drafts after a match of nmin..nmax */
    uint32_t spec_method, draft_rows;       /* GCPU_SPEC_*; EAGLE: draft state rows (spec_k drafts each) */
    uint32_t mixed_nlog, n_ckpt;            /* logits rows of every MIXED graph (0: one per row); with speculation
                                               a mixed step's decode rows carry drafts, so they need more.
                                               n_ckpt: hybrid prompt cache, recurrent-state checkpoints kept */
    /* Hybrid state-space models (vLLM >= 0.32 adapter): prefill steps run PREFILL graphs (see pf_pad) and
     * alternate with decode steps; every cache group except the paged one needs fg_nblk[g] blocks per request
     * (recurrent and conv states: 1 + spec_k with speculation, the state after each verified token; circular
     * buffers: 1), reserved statically: slot s, fixed group g, column c owns block
     * 1 + s * fg_spb + fg_off[g] + (rot + c) % fg_nblk[g], where rot (per slot) makes column 0 the current state.
     * fg_off and fg_spb are filled in by the engine. The paged group's table is block_table, its slot-mapping row
     * slot_mapping. */
    uint32_t hybrid, ids_i32, nfg, pg_sm_row;
    uint32_t ngram_n, ngram_eos, ngram_stride;   /* n-gram context: ngram_n tokens before a row's input */
    uint32_t debug_step;                    /* 1: the loop ends after every iteration (the host relaunches it) */
    uint32_t fg_bs[GCPU_MAX_FIXED], fg_width[GCPU_MAX_FIXED], fg_circular[GCPU_MAX_FIXED], fg_sm_row[GCPU_MAX_FIXED];
    uint32_t fg_nblk[GCPU_MAX_FIXED], fg_off[GCPU_MAX_FIXED], fg_spb;
    uint32_t pf_pad;                        /* hybrid: 1 = a PREFILL graph of 2P rows takes up to P prompt rows of 1..T
                                               tokens each (T = size / P), packed; its other rows are padding rows
                                               (null blocks) holding the rest of its tokens, at most T each */
    uint32_t graph_kind[GCPU_MAX_GRAPHS];
    uint32_t graph_size[GCPU_MAX_GRAPHS];   /* tokens */
    uint32_t graph_rows[GCPU_MAX_GRAPHS];   /* rows (sequences); == size for DECODE */
    uint32_t graph_ns[GCPU_MAX_GRAPHS];     /* measured duration of one replay at boot (0 = unknown) */
    void *graphs[GCPU_MAX_GRAPHS];          /* raw cudaGraph_t captured from the library */
    int64_t *input_ids, *positions, *slot_mapping;   /* [max_tokens] */
    int32_t *block_table;                   /* [max_rows, max_blocks_per_seq] */
    int32_t *seq_lens;                      /* [max_rows] */
    int64_t *logits_idx;                    /* [max_logits] token index of each logits row */
    float *logits;                          /* [max_logits, logits_stride], written by the graphs */
    int32_t *query_start_loc;               /* [max_rows + 1] cumulative query lengths (varlen attention) */
    /* EAGLE-3 draft state (int64, [draft_rows] unless noted): set up by gcpu per step, advanced by the graphs */
    int64_t *d_ids, *d_pos, *d_lim, *d_gidx;
    int64_t *d_first, *d_step;              /* [1] */
    int64_t *d_drafts;                      /* [spec_k, draft_rows]: the draft tokens of each replay */
    /* hybrid */
    int32_t *fg_bt[GCPU_MAX_FIXED];         /* [max_rows, fg_width[g]] block table of fixed group g */
    int64_t *sm_base;                       /* [groups, max_tokens] slot mappings (row g = group g) */
    int32_t *ngram_ctx;                     /* [max_rows, ngram_stride] */
    uint8_t *is_padding;                    /* [max_tokens] */
    int32_t *nacc;                          /* hybrid with speculation: [max_rows] tokens accepted by each row's
                                               last step (1 + accepted drafts; 1 after a prefill), or null */
    /* hybrid prompt cache: the library's KV pool is one buffer of nblocks pages of kv_page_bytes; a block id is a
       page (all of its group's layers). Checkpoints copy a slot's state pages (column 0 of every fixed group). */
    uint8_t *kv_pool;
    uint64_t kv_page_bytes;
    /* MTP drafts without a first replay (null: not offered). When cu_greedy[0] is 1 (gcpu: every row of the step
       samples greedily), a DECODE or VERIFY graph runs the draft head over its tokens with the target's own greedy
       token as each one's successor and writes the head's greedy token of every step token to cu_tok [max_tokens]
       (and its hidden state, kept by the library), so the next step's first draft of a row is cu_tok at the row's
       last valid position and its replays start with the second draft (d_first = 2). */
    int64_t *cu_tok, *cu_greedy;
    int64_t *c_ids;                         /* [max_tokens] each step token's sampled successor, for CATCHUP graphs */
} GcpuBoot;

#ifdef __cplusplus
static_assert(sizeof(GcpuReq) == 128, "GcpuReq header must be 128 bytes");
static_assert(sizeof(GcpuTok) == 32, "GcpuTok must be 32 bytes");
static_assert(sizeof(GcpuCtrl) <= 4096, "GcpuCtrl must fit one page");
static_assert(offsetof(GcpuCtrl, lane_in) == 128 && offsetof(GcpuCtrl, lane_out) == 128 + 16 * GCPU_MAX_CLIENTS,
              "lane arrays at fixed offsets");
#endif
