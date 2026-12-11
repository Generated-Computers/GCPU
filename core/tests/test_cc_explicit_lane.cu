// Live GPU end-to-end test of core/csrc/engine.cu in Confidential Computing explicit-DMA encrypted lane mode
// (GCPU_CC_EXPLICIT=1): ZERO cudaHostRegisterMapped zero-copy host pointers; prompts & generated tokens cross
// PCIe ONLY as ChaCha20-Poly1305 ciphertext over explicit cudaMemcpyAsync DMA.
#include "../csrc/abi.h"
#include "../../sandbox/csrc/sbx_net_crypto.h"

#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
int gcpu_engine_create(const GcpuBoot *bp, const char *shm_name, void **out);
int gcpu_engine_launch(void *e);
int gcpu_engine_sync(void *e);
void gcpu_engine_destroy(void *e, int unlink_shm);
void *gcpu_engine_shm(void *e);
const char *gcpu_engine_error();
int gcpu_engine_cc_enabled(void *e);
int gcpu_cc_selftest(void *e);
int gcpu_cc_handshake(void *e, uint32_t lane, const uint8_t client_pub32[32], uint8_t gpu_pub32[32], uint8_t salt16[16]);
int gcpu_cc_submit_sealed(void *e, uint32_t lane, uint64_t seq, const uint8_t *ct, uint32_t ct_len, const uint8_t tag16[16]);
int gcpu_cc_poll_sealed(void *e, uint32_t lane, uint64_t seq, uint8_t *ct_out, uint32_t max_toks, uint32_t *n_toks_out, uint8_t tag16_out[16]);
int gcpu_cc_stop(void *e);
}

// Deterministic toy model kernel captured into CUDA graphs: for each row r, sets highest logit at
// next_tok = (input_ids[logits_idx[r]] + 1) % vocab so greedy decode produces an exact arithmetic sequence.
__global__ void k_mock_model(const int64_t *input_ids, const int64_t *logits_idx, float *logits,
                             uint32_t nrows, uint32_t vocab) {
    uint32_t r = blockIdx.x;
    if (r >= nrows) return;
    int64_t pos = logits_idx[r];
    uint32_t next_tok = (uint32_t)((input_ids[pos] + 1) % vocab);
    for (uint32_t v = threadIdx.x; v < vocab; v += blockDim.x) {
        logits[(size_t)r * vocab + v] = (v == next_tok) ? 10.0f : -10.0f;
    }
}

static void make_nonce(uint8_t out12[12], uint8_t dir, uint64_t seq) {
    out12[0] = dir; out12[1] = 0; out12[2] = 0; out12[3] = 0;
    for (int i = 0; i < 8; i++) out12[4 + i] = (uint8_t)(seq >> (8 * i));
}

static void seal_bytes(const uint8_t key[32], uint8_t dir, uint64_t seq, const char *aad,
                       const uint8_t *pt, uint32_t len, uint8_t *ct, uint8_t tag[16]) {
    uint8_t nonce[12];
    make_nonce(nonce, dir, seq);
    NetCcp ccp;
    chacha_setkey(&ccp.c, key);
    ccp_crypt(&ccp, nonce, (const uint8_t *)aad, (uint32_t)strlen(aad), pt, ct, len, false, tag);
}

static bool open_bytes(const uint8_t key[32], uint8_t dir, uint64_t seq, const char *aad,
                       const uint8_t *ct, uint32_t len, const uint8_t tag[16], uint8_t *pt) {
    uint8_t nonce[12], calc[16];
    make_nonce(nonce, dir, seq);
    NetCcp ccp;
    chacha_setkey(&ccp.c, key);
    ccp_crypt(&ccp, nonce, (const uint8_t *)aad, (uint32_t)strlen(aad), ct, pt, len, true, calc);
    return nc_ct_eq(calc, tag, 16);
}

static cudaGraph_t capture_mock(const int64_t *ids, const int64_t *lidx, float *logits, uint32_t nrows, uint32_t vocab) {
    cudaStream_t s;
    cudaStreamCreate(&s);
    cudaGraph_t g;
    cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
    k_mock_model<<<nrows, 256, 0, s>>>(ids, lidx, logits, nrows, vocab);
    cudaStreamEndCapture(s, &g);
    cudaStreamDestroy(s);
    return g;
}

int main() {
    setenv("GCPU_CC_EXPLICIT", "1", 1);
    const uint32_t vocab = 512, max_tokens = 64, max_rows = 4, max_blocks_per_seq = 16;

    int64_t *d_ids = nullptr, *d_pos = nullptr, *d_sm = nullptr, *d_lidx = nullptr;
    int32_t *d_bt = nullptr, *d_sl = nullptr, *d_qsl = nullptr;
    float *d_logits = nullptr;
    cudaMalloc(&d_ids, sizeof(int64_t) * max_tokens);
    cudaMalloc(&d_pos, sizeof(int64_t) * max_tokens);
    cudaMalloc(&d_sm, sizeof(int64_t) * max_tokens);
    cudaMalloc(&d_lidx, sizeof(int64_t) * max_rows);
    cudaMalloc(&d_bt, sizeof(int32_t) * max_rows * max_blocks_per_seq);
    cudaMalloc(&d_sl, sizeof(int32_t) * max_rows);
    cudaMalloc(&d_qsl, sizeof(int32_t) * (max_rows + 1));
    cudaMalloc(&d_logits, sizeof(float) * max_rows * vocab);

    cudaGraph_t g_dec1 = capture_mock(d_ids, d_lidx, d_logits, 1, vocab);
    cudaGraph_t g_dec4 = capture_mock(d_ids, d_lidx, d_logits, 4, vocab);
    cudaGraph_t g_mix  = capture_mock(d_ids, d_lidx, d_logits, 4, vocab);

    GcpuBoot b{};
    b.nslots = 8; b.nblocks = 64; b.block_size = 16; b.max_blocks_per_seq = max_blocks_per_seq;
    b.max_model_len = 256; b.max_prompt = 64; b.req_cap = 16; b.tok_cap = 512;
    b.vocab = vocab; b.logits_stride = vocab; b.max_tokens = max_tokens; b.max_rows = max_rows;
    b.idle_poll_us = 20; b.n_graphs = 3; b.prefix_cache = 1; b.coalesce_us = 0;
    b.nlanes = 4; b.record_wait_us = 5000; b.tp_size = 1; b.tp_rank = 0;
    b.max_logits = max_rows; b.vocab_offset = 0; b.vocab_total = vocab;
    b.graph_kind[0] = GCPU_GRAPH_DECODE; b.graph_size[0] = 1; b.graph_rows[0] = 1; b.graphs[0] = g_dec1;
    b.graph_kind[1] = GCPU_GRAPH_DECODE; b.graph_size[1] = 4; b.graph_rows[1] = 4; b.graphs[1] = g_dec4;
    b.graph_kind[2] = GCPU_GRAPH_MIXED;  b.graph_size[2] = max_tokens; b.graph_rows[2] = max_rows; b.graphs[2] = g_mix;
    b.input_ids = d_ids; b.positions = d_pos; b.slot_mapping = d_sm;
    b.block_table = d_bt; b.seq_lens = d_sl; b.logits_idx = d_lidx;
    b.logits = d_logits; b.query_start_loc = d_qsl;

    void *eng = nullptr;
    int rc = gcpu_engine_create(&b, "gcpu_cc_test", &eng);
    if (rc != 0) { fprintf(stderr, "engine_create failed: %d (%s)\n", rc, gcpu_engine_error()); return 1; }
    assert(gcpu_engine_cc_enabled(eng) == 1);
    assert(gcpu_engine_shm(eng) == nullptr); // ZERO cudaHostRegisterMapped host memory!
    assert(gcpu_cc_selftest(eng) == 0);
    printf("[1/5] Core engine CC explicit-DMA created (zero cudaHostRegisterMapped, RFC 8439 self-test PASS)\n");

    rc = gcpu_engine_launch(eng);
    assert(rc == 0);

    // 2. X25519 + HKDF-SHA256 handshake on lane 0
    uint8_t cpriv[32], cpub[32], gpub[32], salt[16], shared[32], prk[32], k_c2g[32], k_g2c[32];
    int fd = open("/dev/urandom", O_RDONLY);
    assert(fd >= 0 && read(fd, cpriv, 32) == 32);
    close(fd);
    NetX25519 xw; NetHmac hm;
    assert(x25519_base(&xw, cpub, cpriv));
    assert(gcpu_cc_handshake(eng, 0, cpub, gpub, salt) == 0);
    assert(x25519(&xw, shared, cpriv, gpub));
    hkdf_extract(&hm, NH_SHA256, salt, 16, shared, 32, prk);
    hkdf_expand(&hm, NH_SHA256, prk, 32, (const uint8_t *)"gcpu-core-c2g", 13, k_c2g, 32);
    hkdf_expand(&hm, NH_SHA256, prk, 32, (const uint8_t *)"gcpu-core-g2c", 13, k_g2c, 32);
    printf("[2/5] X25519 + HKDF-SHA256 lane-0 handshake with live resident CUDA graph: PASS\n");

    uint64_t seq_in = 0, seq_out = 0;

    auto send_req = [&](const GcpuReq &hdr, const std::vector<uint32_t> &toks) -> int {
        const uint32_t pt_len = (uint32_t)(sizeof(GcpuReq) + toks.size() * 4);
        std::vector<uint8_t> pt(pt_len), ct(pt_len);
        memcpy(pt.data(), &hdr, sizeof(GcpuReq));
        if (!toks.empty()) memcpy(pt.data() + sizeof(GcpuReq), toks.data(), toks.size() * 4);
        uint8_t tag[16];
        seq_in++;
        seal_bytes(k_c2g, 0, seq_in, "GCPU-CORE-REQ", pt.data(), pt_len, ct.data(), tag);
        return gcpu_cc_submit_sealed(eng, 0, seq_in, ct.data(), pt_len, tag);
    };

    auto recv_turn = [&]() -> std::pair<std::vector<uint32_t>, uint32_t> {
        std::vector<uint32_t> out;
        uint32_t last_flags = 0;
        std::vector<uint8_t> ct(64 * sizeof(GcpuTok)), pt(64 * sizeof(GcpuTok));
        uint8_t tag[16];
        for (int tries = 0; tries < 5000; tries++) {
            uint32_t n = 0;
            uint64_t s = ++seq_out;
            int prc = gcpu_cc_poll_sealed(eng, 0, s, ct.data(), 64, &n, tag);
            assert(prc == 0);
            if (n == 0) { usleep(200); continue; }
            assert(open_bytes(k_g2c, 1, s, "GCPU-CORE-TOK", ct.data(), n * sizeof(GcpuTok), tag, pt.data()));
            const GcpuTok *t = (const GcpuTok *)pt.data();
            for (uint32_t i = 0; i < n; i++) {
                out.push_back(t[i].token);
                last_flags = t[i].flags;
            }
            if (last_flags & GCPU_TOK_FINAL) break;
        }
        return {out, last_flags};
    };

    // 3. Sealed SUBMIT: prompt [10, 20, 30], max_new=8 -> expect exact [31..38]
    GcpuReq r1{};
    r1.type = GCPU_REQ_SUBMIT; r1.req_id = 1001; r1.n_tokens = 3; r1.max_new = 8; r1.temperature = 0.0f;
    assert(send_req(r1, {10, 20, 30}) == 0);
    auto [toks1, fl1] = recv_turn();
    assert(toks1.size() == 8 && (fl1 & GCPU_TOK_FINAL) && (fl1 & GCPU_TOK_LENGTH));
    for (uint32_t i = 0; i < 8; i++) assert(toks1[i] == 31 + i);
    printf("[3/5] Sealed SUBMIT -> resident CUDA graph -> sealed token poll: exact 8/8 tokens PASS\n");

    // 4. Security checks: 1-bit ciphertext tamper (-13) and replay attack (-2)
    {
        std::vector<uint8_t> pt(sizeof(GcpuReq) + 4, 0), ct(sizeof(GcpuReq) + 4);
        GcpuReq bad{}; bad.type = GCPU_REQ_SUBMIT; bad.req_id = 9999; bad.n_tokens = 1; bad.max_new = 1;
        memcpy(pt.data(), &bad, sizeof(bad));
        uint8_t tag[16];
        seal_bytes(k_c2g, 0, seq_in + 1, "GCPU-CORE-REQ", pt.data(), (uint32_t)pt.size(), ct.data(), tag);
        ct[10] ^= 0x01; // flip 1 bit
        int trc = gcpu_cc_submit_sealed(eng, 0, seq_in + 1, ct.data(), (uint32_t)ct.size(), tag);
        assert(trc == -13); // EACCES tamper rejected in GPU HBM!
        // Replay previous seq_in
        int rrc = gcpu_cc_submit_sealed(eng, 0, seq_in, ct.data(), (uint32_t)ct.size(), tag);
        assert(rrc == -2); // replay rejected!
    }
    printf("[4/5] GPU HBM security checks: 1-bit tamper (-13) & replay (-2) rejected PASS\n");

    // 5. Sealed multi-turn agent PARK + RESUME
    GcpuReq r2{};
    r2.type = GCPU_REQ_SUBMIT; r2.req_id = 2002; r2.n_tokens = 1; r2.max_new = 3; r2.flags = GCPU_REQF_PARK;
    assert(send_req(r2, {100}) == 0);
    auto [t2a, f2a] = recv_turn();
    assert(t2a.size() == 3 && t2a[0] == 101 && t2a[2] == 103 && (f2a & GCPU_TOK_PARKED));

    GcpuReq r2b{};
    r2b.type = GCPU_REQ_RESUME; r2b.req_id = 2002; r2b.n_tokens = 1; r2b.max_new = 3; r2b.flags = 0;
    assert(send_req(r2b, {200}) == 0);
    auto [t2b, f2b] = recv_turn();
    assert(t2b.size() == 3 && t2b[0] == 201 && t2b[2] == 203 && (f2b & GCPU_TOK_FINAL) && !(f2b & GCPU_TOK_PARKED));
    printf("[5/5] Sealed multi-turn PARK + RESUME over encrypted GPU HBM lanes: PASS\n");

    assert(gcpu_cc_stop(eng) == 0);
    assert(gcpu_engine_sync(eng) == 0);
    gcpu_engine_destroy(eng, 0);
    cudaGraphDestroy(g_dec1); cudaGraphDestroy(g_dec4); cudaGraphDestroy(g_mix);
    cudaFree(d_ids); cudaFree(d_pos); cudaFree(d_sm); cudaFree(d_lidx);
    cudaFree(d_bt); cudaFree(d_sl); cudaFree(d_qsl); cudaFree(d_logits);
    printf("\nALL CORE ENGINE CC EXPLICIT-DMA ENCRYPTED LANE TESTS PASSED!\n");
    return 0;
}
