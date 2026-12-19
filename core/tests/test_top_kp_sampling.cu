// Live GPU exactness test of temperature, top_k and top_p (nucleus) sampling inside core/csrc/engine.cu's resident
// CUDA graph over a full 152,064-token Qwen-scale vocabulary spanning all 16 SAMPLE_SPLIT blocks.
#include "../csrc/abi.h"

#include <cuda_runtime.h>
#include <unistd.h>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <vector>

extern "C" {
int gcpu_engine_create(const GcpuBoot *bp, const char *shm_name, void **out);
int gcpu_engine_launch(void *e);
int gcpu_engine_sync(void *e);
void gcpu_engine_destroy(void *e, int unlink_shm);
void *gcpu_engine_shm(void *e);
const char *gcpu_engine_error();
}

static constexpr uint32_t kVocab = 152064;

// Writes a controlled 152,064-token logit row with 5 peak tokens scattered across distinct SAMPLE_SPLIT slices:
//   tok 7      -> logit_0 = 10.0
//   tok 25001  -> logit_1 =  9.489174  (exp diff = 0.60 -> ratio 50 : 30)
//   tok 77777  -> logit_2 =  8.796027  (exp diff = 0.30 -> ratio 50 : 30 : 15)
//   tok 120000 -> logit_3 =  7.186589  (exp diff = 0.06 -> small peak)
//   tok 152060 -> logit_4 =  6.493442  (exp diff = 0.03 -> small peak)
//   all other 152,059 tail tokens -> -10.0 (total tail exp mass ~ 152059 * e^-20 = 0.00031, negligible)
// Exact full-vocab softmax at T=1.0:
//   p(7)      = 1.00 / 1.99 = 0.5025
//   p(25001)  = 0.60 / 1.99 = 0.3015   (cum = 0.8040 >= 0.75!)
//   p(77777)  = 0.30 / 1.99 = 0.1508   (cum = 0.9548)
//   p(120000) = 0.06 / 1.99 = 0.0302
//   p(152060) = 0.03 / 1.99 = 0.0151
__global__ void k_synthetic_logits(float *logits, uint32_t nrows, uint32_t vocab) {
    uint32_t r = blockIdx.x;
    if (r >= nrows) return;
    float *row = logits + (size_t)r * vocab;
    for (uint32_t v = threadIdx.x; v < vocab; v += blockDim.x) {
        row[v] = -10.0f;
    }
    if (threadIdx.x == 0) {
        row[7]      = 10.000000f;
        row[25001]  = 10.000000f + logf(0.60f);
        row[77777]  = 10.000000f + logf(0.30f);
        row[120000] = 10.000000f + logf(0.06f);
        row[152060] = 10.000000f + logf(0.03f);
    }
}

static cudaGraph_t capture_synth(float *logits, uint32_t nrows) {
    cudaStream_t s;
    cudaStreamCreate(&s);
    cudaGraph_t g;
    cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
    k_synthetic_logits<<<nrows, 256, 0, s>>>(logits, nrows, kVocab);
    cudaStreamEndCapture(s, &g);
    cudaStreamDestroy(s);
    return g;
}

static uint32_t fmix32_h(uint32_t h) {
    h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13; h *= 0xc2b2ae35u; h ^= h >> 16;
    return h;
}

static std::vector<uint32_t> run_req(GcpuCtrl *ctrl, uint8_t *shm, uint64_t &req_seq, uint64_t &tok_head,
                                     uint64_t rid, float temp, uint32_t seed, uint32_t max_new, uint32_t top_kp) {
    uint8_t *req_ring = shm + ctrl->req_off;
    const GcpuTok *tok_ring = (const GcpuTok *)(shm + ctrl->tok_off);
    uint8_t *slot = req_ring + (req_seq % ctrl->req_cap) * ctrl->req_rec_bytes;
    memset(slot, 0, sizeof(GcpuReq) + 4);
    GcpuReq *h = (GcpuReq *)slot;
    h->magic = GCPU_REQ_MAGIC;
    h->type = GCPU_REQ_SUBMIT;
    h->req_id = rid;
    h->seq = req_seq;
    h->n_tokens = 1;
    h->max_new = max_new;
    h->temperature = temp;
    h->seed = seed;
    h->top_kp = top_kp;
    *(uint32_t *)(slot + sizeof(GcpuReq)) = 1u;
    uint32_t sum = 0;
    const uint32_t *w = (const uint32_t *)slot;
    for (uint32_t i = 0; i < GCPU_REQ_CHECK_WORDS; ++i) sum += fmix32_h(w[i] ^ (i * 0x9E3779B9u));
    sum += fmix32_h(1u ^ (GCPU_REQ_CHECK_WORDS * 0x9E3779B9u));
    h->check = fmix32_h(sum);
    __sync_synchronize();
    req_seq++;
    ctrl->lane_in[0].req_tail = req_seq;
    __sync_synchronize();

    std::vector<uint32_t> out;
    for (int tries = 0; tries < 20000; tries++) {
        uint64_t tail = *(volatile uint64_t *)&ctrl->lane_out[0].tok_tail;
        __sync_synchronize();
        while (tok_head < tail) {
            const GcpuTok &t = tok_ring[tok_head % ctrl->tok_cap];
            tok_head++;
            ctrl->lane_in[0].tok_head = tok_head;
            assert(!(t.flags & GCPU_TOK_REJECTED));
            out.push_back(t.token);
            if (t.flags & GCPU_TOK_FINAL) return out;
        }
        usleep(100);
    }
    fprintf(stderr, "timeout waiting for req %llu\n", (unsigned long long)rid);
    exit(1);
}

int main() {
    const uint32_t max_tokens = 32, max_rows = 4, max_blocks_per_seq = 16;
    int64_t *d_ids, *d_pos, *d_sm, *d_lidx;
    int32_t *d_bt, *d_sl, *d_qsl;
    float *d_logits;
    cudaMalloc(&d_ids, sizeof(int64_t) * max_tokens);
    cudaMalloc(&d_pos, sizeof(int64_t) * max_tokens);
    cudaMalloc(&d_sm, sizeof(int64_t) * max_tokens);
    cudaMalloc(&d_lidx, sizeof(int64_t) * max_rows);
    cudaMalloc(&d_bt, sizeof(int32_t) * max_rows * max_blocks_per_seq);
    cudaMalloc(&d_sl, sizeof(int32_t) * max_rows);
    cudaMalloc(&d_qsl, sizeof(int32_t) * (max_rows + 1));
    cudaMalloc(&d_logits, sizeof(float) * max_rows * kVocab);

    cudaGraph_t g_dec1 = capture_synth(d_logits, 1);
    cudaGraph_t g_mix  = capture_synth(d_logits, max_rows);

    GcpuBoot b{};
    b.nslots = 8; b.nblocks = 64; b.block_size = 16; b.max_blocks_per_seq = max_blocks_per_seq;
    b.max_model_len = 256; b.max_prompt = 32; b.req_cap = 16; b.tok_cap = 512;
    b.vocab = kVocab; b.logits_stride = kVocab; b.max_tokens = max_tokens; b.max_rows = max_rows;
    b.idle_poll_us = 10; b.n_graphs = 2; b.prefix_cache = 0; b.nlanes = 1; b.record_wait_us = 5000;
    b.tp_size = 1; b.tp_rank = 0; b.max_logits = max_rows; b.vocab_offset = 0; b.vocab_total = kVocab;
    b.graph_kind[0] = GCPU_GRAPH_DECODE; b.graph_size[0] = 1; b.graph_rows[0] = 1; b.graphs[0] = g_dec1;
    b.graph_kind[1] = GCPU_GRAPH_MIXED;  b.graph_size[1] = max_tokens; b.graph_rows[1] = max_rows; b.graphs[1] = g_mix;
    b.input_ids = d_ids; b.positions = d_pos; b.slot_mapping = d_sm;
    b.block_table = d_bt; b.seq_lens = d_sl; b.logits_idx = d_lidx;
    b.logits = d_logits; b.query_start_loc = d_qsl;

    void *eng = nullptr;
    int rc = gcpu_engine_create(&b, "gcpu_topkp_test", &eng);
    if (rc != 0) { fprintf(stderr, "create failed: %d (%s)\n", rc, gcpu_engine_error()); return 1; }
    uint8_t *shm = (uint8_t *)gcpu_engine_shm(eng);
    GcpuCtrl *ctrl = (GcpuCtrl *)shm;
    ctrl->lane_in[0].tok_head = 0;
    assert(gcpu_engine_launch(eng) == 0);

    uint64_t req_seq = 0, tok_head = 0, rid = 1;

    // [1/7] top_k = 1 at high T=5.0 -> MUST always pick argmax (token 7)
    {
        auto out = run_req(ctrl, shm, req_seq, tok_head, rid++, 5.0f, 123, 16, GCPU_PACK_TOPKP(1, 0));
        assert(out.size() == 16);
        for (uint32_t t : out) assert(t == 7u);
        printf("[1/7] top_k=1 at T=5.0 over 152,064 vocab: 16/16 exact argmax (tok 7) PASS\n");
    }

    // [2/7] top_k = 5 at T=2.0 -> 100/100 tokens strictly inside {7, 25001, 77777, 120000, 152060} (0 tail leaks)
    {
        const std::set<uint32_t> top5 = {7u, 25001u, 77777u, 120000u, 152060u};
        std::set<uint32_t> seen;
        auto out = run_req(ctrl, shm, req_seq, tok_head, rid++, 2.0f, 456, 100, GCPU_PACK_TOPKP(5, 0));
        assert(out.size() == 100);
        for (uint32_t t : out) { assert(top5.count(t) == 1); seen.insert(t); }
        assert(seen.size() >= 4); // diverse sampling across the top-5 peaks
        printf("[2/7] top_k=5 at T=2.0 over 152,064 vocab: 100/100 strictly in top-5 (%zu/5 distinct, 0 tail leaks) PASS\n", seen.size());
    }

    // [3/7] top_p = 0.75 (top_k = 0) at T=1.0 -> p(7)=0.5025, p(25001)=0.3015 (cum=0.804 >= 0.75) -> ONLY {7, 25001}!
    {
        const uint32_t tp_q16 = (uint32_t)lround(0.75 * 65535.0);
        auto out = run_req(ctrl, shm, req_seq, tok_head, rid++, 1.0f, 789, 100, GCPU_PACK_TOPKP(0, tp_q16));
        assert(out.size() == 100);
        int c0 = 0, c1 = 0;
        for (uint32_t t : out) {
            assert(t == 7u || t == 25001u);
            if (t == 7u) c0++; else c1++;
        }
        assert(c0 > 35 && c1 > 15); // expected ~62 vs ~38 (0.5025 / 0.804 vs 0.3015 / 0.804)
        printf("[3/7] top_p=0.75 (top_k=0) over 152,064 vocab: 100/100 strictly in nucleus {7:%d, 25001:%d} (0 leaks) PASS\n", c0, c1);
    }

    // [4/7] Combined top_k=3 + top_p=0.90 at T=1.0 -> over top-3 {1.0, 0.6, 0.3} sum=1.9 -> p=(0.526, 0.316, 0.158),
    //       cum=(0.526, 0.842, 1.000) -> all 3 survive, and 0 of {120000, 152060, tail}!
    {
        const uint32_t tp_q16 = (uint32_t)lround(0.90 * 65535.0);
        auto out = run_req(ctrl, shm, req_seq, tok_head, rid++, 1.0f, 321, 100, GCPU_PACK_TOPKP(3, tp_q16));
        assert(out.size() == 100);
        int c0 = 0, c1 = 0, c2 = 0;
        for (uint32_t t : out) {
            assert(t == 7u || t == 25001u || t == 77777u);
            if (t == 7u) c0++; else if (t == 25001u) c1++; else c2++;
        }
        assert(c0 > 30 && c1 > 15 && c2 > 5);
        printf("[4/7] Combined top_k=3 + top_p=0.90: 100/100 strictly in {7:%d, 25001:%d, 77777:%d} PASS\n", c0, c1, c2);
    }

    // [5/7] Determinism: identical (seed, req_id) produces 100% bit-identical filtered sequence
    {
        const uint32_t tp_q16 = (uint32_t)lround(0.92 * 65535.0);
        auto a = run_req(ctrl, shm, req_seq, tok_head, 5000, 0.8f, 4242, 32, GCPU_PACK_TOPKP(5, tp_q16));
        auto b2 = run_req(ctrl, shm, req_seq, tok_head, 5000, 0.8f, 4242, 32, GCPU_PACK_TOPKP(5, tp_q16));
        assert(a == b2);
        printf("[5/7] Deterministic seeded top_k+top_p sampling: 32/32 bit-identical PASS\n");
    }

    // [6/7] Full-vocab Gumbel-max (no top_k / top_p) at T=0.25: the tail is 80 nats below the peaks, so every token
    //       must be one of the 5 peaks. The noise is -log(-log(u)) for one u per token: a u of exactly 1.0 makes it
    //       +inf and picks a random token, which with 24-bit u happened once in 2^24 draws, ~23 times in these 2,500
    //       steps (issue #4).
    {
        const std::set<uint32_t> top5 = {7u, 25001u, 77777u, 120000u, 152060u};
        uint32_t n = 0, leaks = 0, c7 = 0;
        for (uint32_t r = 0; r < 10; ++r) {
            auto out = run_req(ctrl, shm, req_seq, tok_head, 6000 + r, 0.25f, 1000 + r, 250, 0);
            assert(out.size() == 250);
            for (uint32_t t : out) {
                n++; c7 += t == 7u;
                if (!top5.count(t)) { if (leaks < 5) printf("      leak: token %u\n", t); leaks++; }
            }
        }
        if (leaks) { printf("[6/7] full-vocab Gumbel-max at T=0.25: %u/%u tokens outside the 5 peaks FAIL\n", leaks, n); return 1; }
        assert(c7 > n * 8 / 10);   // p(7) = 0.88
        printf("[6/7] full-vocab Gumbel-max at T=0.25: %u/%u tokens in the 5 peaks (tok 7: %u) PASS\n", n, n, c7);
    }

    // [7/7] A seed is a seed: two requests (different ids) with the same seed draw the same tokens, at plain temperature
    //       and with top_k / top_p; another seed draws others. (OpenAI's `seed`: the noise must not depend on the id.)
    {
        for (uint32_t kp : {0u, GCPU_PACK_TOPKP(5, (uint32_t)lround(0.95 * 65535.0))}) {
            auto a = run_req(ctrl, shm, req_seq, tok_head, 7001 + kp, 1.0f, 99, 64, kp);
            auto b2 = run_req(ctrl, shm, req_seq, tok_head, 7002 + kp, 1.0f, 99, 64, kp);
            auto c = run_req(ctrl, shm, req_seq, tok_head, 7003 + kp, 1.0f, 98, 64, kp);
            if (a != b2 || a == c) { printf("[7/7] same seed, other request id: %s; other seed: %s FAIL\n",
                                            a == b2 ? "same" : "different", a == c ? "same" : "different"); return 1; }
        }
        printf("[7/7] same seed on two requests: 64/64 identical tokens (also with top_k + top_p); another seed differs PASS\n");
    }

    ctrl->stop = 1;
    __sync_synchronize();
    assert(gcpu_engine_sync(eng) == 0);
    gcpu_engine_destroy(eng, 1);
    cudaGraphDestroy(g_dec1); cudaGraphDestroy(g_mix);
    cudaFree(d_ids); cudaFree(d_pos); cudaFree(d_sm); cudaFree(d_lidx);
    cudaFree(d_bt); cudaFree(d_sl); cudaFree(d_qsl); cudaFree(d_logits);
    printf("\nALL GPU TOP_K + TOP_P NUCLEUS SAMPLING TESTS PASSED (152,064 VOCAB)!\n");
    return 0;
}
