// sbx_sandbox_gpu.cu - standalone GPU-native multi-tenant sandbox & Confidential Computing enclave library.
//
// Builds into sandbox/csrc/libsbx_sandbox_gpu.so (links parallel -dc shell units sbx_{awk,jq,git}_cu.o).
// Provides:
//   1. Instant zero-container VRAM sandboxes (sbx_gpu_create / exec / put / del / list / destroy) with
//      O(1) Copy-on-Write VRAM forking (sbx_gpu_fork_cow -> sbx_vfs_clone_cow_block).
//   2. End-to-end encrypted GPU enclave execution (sbx_cc_handshake / exec_sealed / put_sealed / read_sealed)
//      using X25519 (RFC 7748) + HKDF-SHA256 + ChaCha20-Poly1305 AEAD (RFC 8439) inside GPU HBM, with
//      EXPLICIT cudaMemcpyAsync DMA only (zero cudaHostRegisterMapped zero-copy host pointers) — matching
//      NVIDIA H100/H200/B200 Confidential Computing hardware rules.
#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#include "sbx_sh_exec.h"
#include "sbx_net_crypto.h"

namespace {

constexpr uint32_t kMaxInBuf  = 4u << 20;   // 4 MiB max sealed command/file upload
constexpr uint32_t kMaxOutBuf = 4u << 20;   // 4 MiB max stdout/stderr output

struct CcState {
    uint8_t k_c2g[32];         // client -> GPU ChaCha20-Poly1305 key (lives ONLY in GPU HBM)
    uint8_t k_g2c[32];         // GPU -> client ChaCha20-Poly1305 key (lives ONLY in GPU HBM)
    uint64_t last_seq_in;      // monotonic anti-replay counter
    uint32_t ready;            // 1 after X25519 + HKDF handshake completes
    uint32_t pad;
    NetCcp ccp;                // arena-resident AEAD state (off kernel stack)
    NetX25519 x25519_ws;       // arena-resident X25519 scratch
    NetHmac hmac_ws;           // arena-resident HKDF scratch
};

struct GpuSessionDev {
    SbxVfs V;
    SbxArena A;
    SbxBuf out;
    SbxRe re;
    int32_t re_scratch[8 * SBX_RE_MAXI + 64];
    SbxSh sh;
    CcState cc;
    uint32_t status_out;
    int32_t exit_out;
    uint32_t out_len;
    uint64_t gpu_ns;
};

struct GpuSession {
    GpuSessionDev *dev;        // device pointer to GpuSessionDev
    uint8_t *vfs_slab;         // device pointer to VFS backing memory (ino + htab + paths + data)
    uint8_t *arena_mem;        // device pointer to arena
    uint8_t *out_mem;          // device pointer to plaintext output buffer (inside HBM)
    uint8_t *io_in;            // device pointer to explicit-DMA input staging buffer (kMaxInBuf)
    uint8_t *io_out;           // device pointer to explicit-DMA output staging buffer (kMaxOutBuf)
    uint8_t *pt_scratch;       // device pointer to HBM-only plaintext scratch (wiped after each CC op)
    uint32_t ino_cap;
    uint64_t data_cap;
    uint64_t arena_cap;
    uint8_t *cow_base_ref;     // non-null if CoW child borrows parent's data buffer (parent must outlive or refcount)
    cudaStream_t stream;
    std::mutex mu;
};

std::mutex g_init_mu;
bool g_inited = false;
NetRng *g_drbg_dev = nullptr;

__device__ __forceinline__ uint64_t now_ns() {
    uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}

__device__ static inline void make_nonce(uint8_t out12[12], uint8_t dir, uint64_t seq) {
    out12[0] = dir; out12[1] = 0; out12[2] = 0; out12[3] = 0;
    for (int i = 0; i < 8; i++) out12[4 + i] = (uint8_t)(seq >> (8 * i));
}

__global__ void k_seed_drbg(NetRng *r, const uint8_t *seed32) {
    if (threadIdx.x == 0 && blockIdx.x == 0) rng_seed(r, seed32);
}

__global__ void k_init_session(GpuSessionDev *S, uint8_t *vfs_slab, uint32_t ino_cap, uint64_t data_cap,
                               uint8_t *arena_mem, uint64_t arena_cap, uint8_t *out_mem) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    memset(&S->V, 0, sizeof(SbxVfs));
    uint32_t hcap = 1; while (hcap < 2 * ino_cap) hcap <<= 1;
    uint32_t pcap = ino_cap * 128u;
    uint8_t *m = vfs_slab;
    S->V.ino = (SbxInode *)m; m += (size_t)ino_cap * sizeof(SbxInode);
    S->V.htab = (uint32_t *)m; m += (size_t)hcap * sizeof(uint32_t);
    S->V.paths = m; m += pcap;
    S->V.data = m;
    S->V.ino_cap = ino_cap; S->V.hcap = hcap; S->V.paths_cap = pcap; S->V.data_cap = data_cap;
    sbx_vfs_init(&S->V);
    sbx_sys_populate(&S->V);
    S->V.sealed = 1;
    S->A.p = arena_mem; S->A.cap = arena_cap; S->A.n = 0; S->A.oom = 0;
    S->out.p = out_mem; S->out.cap = kMaxOutBuf; S->out.n = 0; S->out.trunc = 0;
    memset(&S->cc, 0, sizeof(CcState));
}

__global__ void k_fork_cow(GpuSessionDev *dst, const GpuSessionDev *src, uint8_t *vfs_slab,
                           uint32_t ino_cap, uint64_t data_cap, uint8_t *arena_mem, uint64_t arena_cap,
                           uint8_t *out_mem) {
    const uint64_t t0 = now_ns();
    if (threadIdx.x == 0) {
        memset(&dst->V, 0, sizeof(SbxVfs));
        uint32_t hcap = 1; while (hcap < 2 * ino_cap) hcap <<= 1;
        uint32_t pcap = ino_cap * 128u;
        uint8_t *m = vfs_slab;
        dst->V.ino = (SbxInode *)m; m += (size_t)ino_cap * sizeof(SbxInode);
        dst->V.htab = (uint32_t *)m; m += (size_t)hcap * sizeof(uint32_t);
        dst->V.paths = m; m += pcap;
        dst->V.data = m;
        dst->V.ino_cap = ino_cap; dst->V.hcap = hcap; dst->V.paths_cap = pcap; dst->V.data_cap = data_cap;
        dst->A.p = arena_mem; dst->A.cap = arena_cap; dst->A.n = 0; dst->A.oom = 0;
        dst->out.p = out_mem; dst->out.cap = kMaxOutBuf; dst->out.n = 0; dst->out.trunc = 0;
        memset(&dst->cc, 0, sizeof(CcState));
    }
    __syncthreads();
    bool ok = sbx_vfs_clone_cow_block(&dst->V, &src->V);
    if (threadIdx.x == 0) {
        dst->status_out = ok ? 0u : 1u;
        dst->gpu_ns = now_ns() - t0;
    }
}

__device__ static int exec_sh_internal(GpuSessionDev *S, const uint8_t *cmd, uint32_t cmd_len) {
    S->A.n = 0; S->A.oom = 0;
    S->out.n = 0; S->out.trunc = 0;
    SbxCtx C;
    C.V = &S->V; C.A = &S->A; C.out = &S->out; C.re = &S->re; C.re_scratch = S->re_scratch;
    SbxSh *sh = &S->sh;
    memset(sh, 0, sizeof(SbxSh));
    sh->C = &C; sh->ncwd = 0; sh->gpu_only = 1;
    sh_setvar(sh, (const uint8_t *)"HOME", 4, (const uint8_t *)SBX_ROOT, SBX_ROOT_LEN);
    sh_setvar(sh, (const uint8_t *)"PWD", 3, (const uint8_t *)SBX_ROOT, SBX_ROOT_LEN);
    sh_setvar(sh, (const uint8_t *)"USER", 4, (const uint8_t *)"agent", 5);
    sh_setvar(sh, (const uint8_t *)"PATH", 4, (const uint8_t *)"/usr/bin:/bin", 13);
    sh_setvar(sh, (const uint8_t *)"LANG", 4, (const uint8_t *)"C.UTF-8", 7);
    sh_setvar(sh, (const uint8_t *)"SHELL", 5, (const uint8_t *)"/bin/bash", 9);
    int st = sbx_sh_run(sh, cmd, cmd_len);
    if (st == SBX_UNSUPPORTED) {
        S->out.n = 0;
        sb_s(&S->out, "Error: not available on this GPU system");
        if (sh->why) { sb_s(&S->out, ": "); sb_s(&S->out, sh->why); }
        sb_c(&S->out, '\n');
        st = 126;
    }
    return st;
}

__global__ void k_exec(GpuSessionDev *S, const uint8_t *cmd, uint32_t cmd_len) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const uint64_t t0 = now_ns();
    S->exit_out = exec_sh_internal(S, cmd, cmd_len);
    S->out_len = S->out.n;
    S->gpu_ns = now_ns() - t0;
}

__global__ void k_put_file(GpuSessionDev *S, const uint8_t *path, uint32_t plen, const uint8_t *data, uint32_t dlen) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    S->A.n = 0;
    uint8_t *rel = sbx_tmp(&S->A, SBX_PATH_MAX);
    int r = sbx_path_norm((const uint8_t *)"", 0, path, plen, rel);
    if (r <= 0) { S->status_out = 1; return; }
    int idx = sbx_vfs_write(&S->V, rel, (uint32_t)r, data, dlen);
    S->status_out = (idx >= 0) ? 0u : 2u;
}

__global__ void k_del_file(GpuSessionDev *S, const uint8_t *path, uint32_t plen) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    S->A.n = 0;
    uint8_t *rel = sbx_tmp(&S->A, SBX_PATH_MAX);
    int r = sbx_path_norm((const uint8_t *)"", 0, path, plen, rel);
    if (r <= 0) { S->status_out = 1; return; }
    int idx = sbx_vfs_lookup(&S->V, rel, (uint32_t)r);
    if (idx < 0) { S->status_out = 2; return; }
    sbx_vfs_unlink(&S->V, idx);
    S->status_out = 0;
}

// Export all live /workspace files into io_out as: [u32 nfiles] then [u32 plen][path][u32 dlen][data]...
__global__ void k_export_files(GpuSessionDev *S, uint8_t *out_buf, uint32_t cap) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const SbxVfs *V = &S->V;
    uint32_t o = 4, nf = 0;
    for (uint32_t i = 0; i < V->n_ino; i++) {
        const SbxInode &I = V->ino[i];
        if ((I.flags & (SBX_I_USED | SBX_I_DEAD | SBX_I_DIR)) != SBX_I_USED) continue;
        if (I.path_len && SBX_RESERVED(V->paths[I.path_off])) continue;
        if (o + 8u + I.path_len + I.size > cap) break;
        nc_putle32(out_buf + o, I.path_len); o += 4;
        nc_cpy(out_buf + o, V->paths + I.path_off, I.path_len); o += I.path_len;
        nc_putle32(out_buf + o, I.size); o += 4;
        if (I.size) {
            nc_cpy(out_buf + o, sbx_vfs_data(V, (int)i), I.size);
            o += I.size;
        }
        nf++;
    }
    nc_putle32(out_buf, nf);
    S->out_len = o;
}

// ---- Confidential Computing Enclave Kernels (X25519 + HKDF-SHA256 + ChaCha20-Poly1305 inside GPU HBM)

__global__ void k_cc_handshake(GpuSessionDev *S, NetRng *drbg, const uint8_t *client_pub32, uint8_t *out48) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    uint8_t priv[32], pub[32], shared[32], salt[16], prk[32];
    rng_bytes(drbg, priv, 32);
    rng_bytes(drbg, salt, 16);
    bool ok = x25519_base(&S->cc.x25519_ws, pub, priv);
    if (ok) ok = x25519(&S->cc.x25519_ws, shared, priv, client_pub32);
    if (ok) {
        hkdf_extract(&S->cc.hmac_ws, NH_SHA256, salt, 16, shared, 32, prk);
        hkdf_expand(&S->cc.hmac_ws, NH_SHA256, prk, 32, (const uint8_t *)"gcpu-cc-c2g", 11, S->cc.k_c2g, 32);
        hkdf_expand(&S->cc.hmac_ws, NH_SHA256, prk, 32, (const uint8_t *)"gcpu-cc-g2c", 11, S->cc.k_g2c, 32);
        S->cc.last_seq_in = 0;
        S->cc.ready = 1;
        nc_cpy(out48, pub, 32);
        nc_cpy(out48 + 32, salt, 16);
        S->status_out = 0;
    } else {
        S->status_out = 1;
    }
    nc_zero(priv, 32); nc_zero(shared, 32); nc_zero(prk, 32);
}

__global__ void k_cc_exec_sealed(GpuSessionDev *S, uint64_t seq, const uint8_t *ct_in, uint32_t ct_len,
                                 const uint8_t *tag_in16, uint8_t *pt_buf, uint8_t *ct_out) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const uint64_t t0 = now_ns();
    if (!S->cc.ready || seq == 0 || seq <= S->cc.last_seq_in || ct_len > kMaxInBuf) {
        S->status_out = 2; return;
    }
    uint8_t nonce[12], calc_tag[16];
    make_nonce(nonce, 0, seq);
    chacha_setkey(&S->cc.ccp.c, S->cc.k_c2g);
    ccp_crypt(&S->cc.ccp, nonce, (const uint8_t *)"GCPU-CC-CMD", 11, ct_in, pt_buf, ct_len, true, calc_tag);
    if (!nc_ct_eq(calc_tag, tag_in16, 16)) {
        nc_zero(pt_buf, ct_len);
        S->status_out = 13; // EACCES: tampered ciphertext or wrong key/nonce
        return;
    }
    S->cc.last_seq_in = seq;
    int st = exec_sh_internal(S, pt_buf, ct_len);
    nc_zero(pt_buf, ct_len);

    // Plaintext response in HBM: [i32 exit_code][stdout+stderr]
    uint32_t n = S->out.n;
    if (n > kMaxOutBuf - 20) n = kMaxOutBuf - 20;
    nc_putle32(pt_buf, (uint32_t)st);
    nc_cpy(pt_buf + 4, S->out.p, n);
    nc_zero(S->out.p, S->out.n);

    // Encrypt response in HBM; layout in ct_out: [ct (4+n bytes)][tag16]
    make_nonce(nonce, 1, seq);
    chacha_setkey(&S->cc.ccp.c, S->cc.k_g2c);
    ccp_crypt(&S->cc.ccp, nonce, (const uint8_t *)"GCPU-CC-OUT", 11, pt_buf, ct_out, 4u + n, false, ct_out + 4u + n);
    nc_zero(pt_buf, 4u + n);
    S->out_len = 4u + n;
    S->status_out = 0;
    S->gpu_ns = now_ns() - t0;
}

// Sealed file upload: plaintext = [u32 path_len][path][u32 data_len][data]
__global__ void k_cc_put_sealed(GpuSessionDev *S, uint64_t seq, const uint8_t *ct_in, uint32_t ct_len,
                                const uint8_t *tag_in16, uint8_t *pt_buf) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (!S->cc.ready || seq == 0 || seq <= S->cc.last_seq_in || ct_len < 8 || ct_len > kMaxInBuf) {
        S->status_out = 2; return;
    }
    uint8_t nonce[12], calc_tag[16];
    make_nonce(nonce, 0, seq);
    chacha_setkey(&S->cc.ccp.c, S->cc.k_c2g);
    ccp_crypt(&S->cc.ccp, nonce, (const uint8_t *)"GCPU-CC-PUT", 11, ct_in, pt_buf, ct_len, true, calc_tag);
    if (!nc_ct_eq(calc_tag, tag_in16, 16)) {
        nc_zero(pt_buf, ct_len);
        S->status_out = 13; return;
    }
    S->cc.last_seq_in = seq;
    uint32_t plen = nc_le32(pt_buf);
    if (4u + plen + 4u > ct_len) { nc_zero(pt_buf, ct_len); S->status_out = 3; return; }
    uint32_t dlen = nc_le32(pt_buf + 4u + plen);
    if (8u + plen + dlen > ct_len) { nc_zero(pt_buf, ct_len); S->status_out = 3; return; }
    S->A.n = 0;
    uint8_t *rel = sbx_tmp(&S->A, SBX_PATH_MAX);
    int r = sbx_path_norm((const uint8_t *)"", 0, pt_buf + 4u, plen, rel);
    int idx = (r > 0) ? sbx_vfs_write(&S->V, rel, (uint32_t)r, pt_buf + 8u + plen, dlen) : -1;
    nc_zero(pt_buf, ct_len);
    S->status_out = (idx >= 0) ? 0u : 4u;
}

// Sealed file read: plaintext path -> encrypted [i32 found][file bytes]
__global__ void k_cc_read_sealed(GpuSessionDev *S, uint64_t seq, const uint8_t *ct_in, uint32_t ct_len,
                                 const uint8_t *tag_in16, uint8_t *pt_buf, uint8_t *ct_out) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (!S->cc.ready || seq == 0 || seq <= S->cc.last_seq_in || ct_len > SBX_PATH_MAX) {
        S->status_out = 2; return;
    }
    uint8_t nonce[12], calc_tag[16];
    make_nonce(nonce, 0, seq);
    chacha_setkey(&S->cc.ccp.c, S->cc.k_c2g);
    ccp_crypt(&S->cc.ccp, nonce, (const uint8_t *)"GCPU-CC-GET", 11, ct_in, pt_buf, ct_len, true, calc_tag);
    if (!nc_ct_eq(calc_tag, tag_in16, 16)) {
        nc_zero(pt_buf, ct_len);
        S->status_out = 13; return;
    }
    S->cc.last_seq_in = seq;
    S->A.n = 0;
    uint8_t *rel = sbx_tmp(&S->A, SBX_PATH_MAX);
    int r = sbx_path_norm((const uint8_t *)"", 0, pt_buf, ct_len, rel);
    nc_zero(pt_buf, ct_len);
    int idx = (r > 0) ? sbx_vfs_lookup(&S->V, rel, (uint32_t)r) : -1;
    uint32_t dlen = 0;
    if (idx >= 0 && !(S->V.ino[idx].flags & SBX_I_DIR)) {
        dlen = S->V.ino[idx].size;
        if (dlen > kMaxOutBuf - 20) dlen = kMaxOutBuf - 20;
        nc_putle32(pt_buf, 1u);
        if (dlen) nc_cpy(pt_buf + 4, sbx_vfs_data(&S->V, idx), dlen);
    } else {
        nc_putle32(pt_buf, 0u);
    }
    make_nonce(nonce, 1, seq);
    chacha_setkey(&S->cc.ccp.c, S->cc.k_g2c);
    ccp_crypt(&S->cc.ccp, nonce, (const uint8_t *)"GCPU-CC-FIL", 11, pt_buf, ct_out, 4u + dlen, false, ct_out + 4u + dlen);
    nc_zero(pt_buf, 4u + dlen);
    S->out_len = 4u + dlen;
    S->status_out = 0;
}

__global__ void k_wipe_cc(GpuSessionDev *S) {
    if (threadIdx.x == 0 && blockIdx.x == 0) nc_zero(&S->cc, sizeof(CcState));
}

// Official RFC 8439 §2.8.2 ChaCha20-Poly1305 + RFC 7748 §6.1 X25519 self-test running on the GPU
__global__ void k_cc_selftest(int *ok_out) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    // RFC 8439 §2.8.2 test vector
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
    const uint32_t n = 114;
    chacha_setkey(&ccp.c, key);
    ccp_crypt(&ccp, nonce, aad, 12, (const uint8_t *)pt_str, ct, n, false, tag);
    bool ok = nc_ct_eq(tag, exp_tag, 16);
    chacha_setkey(&ccp.c, key);
    ccp_crypt(&ccp, nonce, aad, 12, ct, dec, n, true, tag2);
    ok = ok && nc_ct_eq(tag2, exp_tag, 16) && nc_ct_eq(dec, (const uint8_t *)pt_str, n);

    // RFC 7748 §6.1 X25519 test vector
    const uint8_t a_priv[32] = {
        0x77,0x07,0x6d,0x0a,0x73,0x18,0xa5,0x7d,0x3c,0x16,0xc1,0x72,0x51,0xb2,0x66,0x45,
        0xdf,0x4c,0x2f,0x87,0xeb,0xc0,0x99,0x2a,0xb1,0x77,0xfb,0xa5,0x1d,0xb9,0x2c,0x2a};
    const uint8_t b_pub[32] = {
        0xde,0x9e,0xdb,0x7d,0x7b,0x7d,0xc1,0xb4,0xd3,0x5b,0x61,0xc2,0xec,0xe4,0x35,0x37,
        0x3f,0x83,0x43,0xc8,0x5b,0x78,0x67,0x4d,0xad,0xfc,0x7e,0x14,0x6f,0x88,0x2b,0x4f};
    const uint8_t exp_ss[32] = {
        0x4a,0x5d,0x9d,0x5b,0xa4,0xce,0x2d,0xe1,0x72,0x8e,0x3b,0xf4,0x80,0x35,0x0f,0x25,
        0xe0,0x7e,0x21,0xc9,0x47,0xd1,0x9e,0x33,0x76,0xf0,0x9b,0x3c,0x1e,0x16,0x17,0x42};
    NetX25519 xw;
    uint8_t ss[32];
    ok = ok && x25519(&xw, ss, a_priv, b_pub) && nc_ct_eq(ss, exp_ss, 32);
    *ok_out = ok ? 0 : 1;
}

size_t vfs_slab_bytes(uint32_t ino_cap, uint64_t data_cap) {
    uint32_t hcap = 1; while (hcap < 2 * ino_cap) hcap <<= 1;
    return (size_t)ino_cap * sizeof(SbxInode) + (size_t)hcap * sizeof(uint32_t)
         + (size_t)ino_cap * 128u + (size_t)data_cap;
}

GpuSession *alloc_session_mem(uint32_t ino_cap, uint64_t data_cap, uint64_t arena_cap) {
    auto *s = new GpuSession();
    memset(&s->dev, 0, sizeof(GpuSession) - sizeof(std::mutex));
    s->ino_cap = ino_cap; s->data_cap = data_cap; s->arena_cap = arena_cap;
    size_t vbytes = vfs_slab_bytes(ino_cap, data_cap);
    if (cudaMalloc(&s->dev, sizeof(GpuSessionDev)) != cudaSuccess ||
        cudaMalloc(&s->vfs_slab, vbytes) != cudaSuccess ||
        cudaMalloc(&s->arena_mem, arena_cap + SBX_ARENA_RESERVE) != cudaSuccess ||
        cudaMalloc(&s->out_mem, kMaxOutBuf) != cudaSuccess ||
        cudaMalloc(&s->io_in, kMaxInBuf + 32) != cudaSuccess ||
        cudaMalloc(&s->io_out, kMaxOutBuf + 32) != cudaSuccess ||
        cudaMalloc(&s->pt_scratch, kMaxOutBuf + 32) != cudaSuccess ||
        cudaStreamCreateWithFlags(&s->stream, cudaStreamNonBlocking) != cudaSuccess) {
        if (s->dev) cudaFree(s->dev);
        if (s->vfs_slab) cudaFree(s->vfs_slab);
        if (s->arena_mem) cudaFree(s->arena_mem);
        if (s->out_mem) cudaFree(s->out_mem);
        if (s->io_in) cudaFree(s->io_in);
        if (s->io_out) cudaFree(s->io_out);
        if (s->pt_scratch) cudaFree(s->pt_scratch);
        delete s;
        return nullptr;
    }
    cudaMemsetAsync(s->vfs_slab, 0, vbytes - data_cap, s->stream); // zero ino + htab + paths
    return s;
}

}  // namespace

extern "C" int sbx_gpu_init(int gpu_id) {
    std::lock_guard<std::mutex> lk(g_init_mu);
    if (g_inited) return 0;
    if (gpu_id >= 0 && cudaSetDevice(gpu_id) != cudaSuccess) return -1;
    if (cudaDeviceSetLimit(cudaLimitStackSize, 8192) != cudaSuccess) return -2;
    uint8_t seed[32];
    int fd = open("/dev/urandom", O_RDONLY);
    if (fd < 0 || read(fd, seed, 32) != 32) { if (fd >= 0) close(fd); return -3; }
    close(fd);
    uint8_t *dseed = nullptr;
    if (cudaMalloc(&g_drbg_dev, sizeof(NetRng)) != cudaSuccess || cudaMalloc(&dseed, 32) != cudaSuccess) return -4;
    cudaMemcpy(dseed, seed, 32, cudaMemcpyHostToDevice);
    k_seed_drbg<<<1, 1>>>(g_drbg_dev, dseed);
    cudaDeviceSynchronize();
    cudaMemset(dseed, 0, 32);
    cudaFree(dseed);
    nc_zero(seed, 32);
    g_inited = true;
    return 0;
}

extern "C" int sbx_cc_selftest() {
    if (!g_inited && sbx_gpu_init(0) != 0) return -1;
    int *dok = nullptr, hok = -1;
    if (cudaMalloc(&dok, sizeof(int)) != cudaSuccess) return -2;
    k_cc_selftest<<<1, 1>>>(dok);
    if (cudaDeviceSynchronize() != cudaSuccess) { cudaFree(dok); return -3; }
    cudaMemcpy(&hok, dok, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(dok);
    return hok;
}

extern "C" void *sbx_gpu_create(uint32_t ino_cap, uint64_t data_cap, uint64_t arena_cap) {
    if (!g_inited && sbx_gpu_init(0) != 0) return nullptr;
    if (!ino_cap) ino_cap = 4096;
    if (!data_cap) data_cap = 16ull << 20;
    if (!arena_cap) arena_cap = 16ull << 20;
    GpuSession *s = alloc_session_mem(ino_cap, data_cap, arena_cap);
    if (!s) return nullptr;
    k_init_session<<<1, 1, 0, s->stream>>>(s->dev, s->vfs_slab, ino_cap, data_cap, s->arena_mem, arena_cap, s->out_mem);
    if (cudaStreamSynchronize(s->stream) != cudaSuccess) { cudaFree(s->dev); delete s; return nullptr; }
    return s;
}

extern "C" void *sbx_gpu_fork_cow(void *parent_hp, double *fork_us_out) {
    GpuSession *p = (GpuSession *)parent_hp;
    if (!p) return nullptr;
    std::lock_guard<std::mutex> lk(p->mu);
    GpuSession *c = alloc_session_mem(p->ino_cap, p->data_cap, p->arena_cap);
    if (!c) return nullptr;
    k_fork_cow<<<1, 256, 0, c->stream>>>(c->dev, p->dev, c->vfs_slab, c->ino_cap, c->data_cap,
                                         c->arena_mem, c->arena_cap, c->out_mem);
    if (cudaStreamSynchronize(c->stream) != cudaSuccess) return nullptr;
    uint32_t st = 1; uint64_t ns = 0;
    cudaMemcpy(&st, &c->dev->status_out, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&ns, &c->dev->gpu_ns, 8, cudaMemcpyDeviceToHost);
    if (fork_us_out) *fork_us_out = (double)ns / 1000.0;
    if (st != 0) return nullptr;
    return c;
}

extern "C" int sbx_gpu_put(void *hp, const char *path, uint32_t plen, const uint8_t *data, uint32_t dlen) {
    GpuSession *s = (GpuSession *)hp;
    if (!s || plen + dlen > kMaxInBuf) return -1;
    std::lock_guard<std::mutex> lk(s->mu);
    cudaMemcpyAsync(s->io_in, path, plen, cudaMemcpyHostToDevice, s->stream);
    if (dlen) cudaMemcpyAsync(s->io_in + plen, data, dlen, cudaMemcpyHostToDevice, s->stream);
    k_put_file<<<1, 1, 0, s->stream>>>(s->dev, s->io_in, plen, s->io_in + plen, dlen);
    uint32_t st = 1;
    cudaMemcpyAsync(&st, &s->dev->status_out, 4, cudaMemcpyDeviceToHost, s->stream);
    cudaStreamSynchronize(s->stream);
    return (int)st;
}

extern "C" int sbx_gpu_del(void *hp, const char *path, uint32_t plen) {
    GpuSession *s = (GpuSession *)hp;
    if (!s || plen > SBX_PATH_MAX) return -1;
    std::lock_guard<std::mutex> lk(s->mu);
    cudaMemcpyAsync(s->io_in, path, plen, cudaMemcpyHostToDevice, s->stream);
    k_del_file<<<1, 1, 0, s->stream>>>(s->dev, s->io_in, plen);
    uint32_t st = 1;
    cudaMemcpyAsync(&st, &s->dev->status_out, 4, cudaMemcpyDeviceToHost, s->stream);
    cudaStreamSynchronize(s->stream);
    return (int)st;
}

extern "C" int sbx_gpu_exec(void *hp, const char *cmd, uint32_t cmd_len, uint8_t *out_buf, uint32_t out_cap,
                            uint32_t *out_len, int32_t *exit_code, double *gpu_us) {
    GpuSession *s = (GpuSession *)hp;
    if (!s || cmd_len > kMaxInBuf) return -1;
    std::lock_guard<std::mutex> lk(s->mu);
    cudaMemcpyAsync(s->io_in, cmd, cmd_len, cudaMemcpyHostToDevice, s->stream);
    k_exec<<<1, 1, 0, s->stream>>>(s->dev, s->io_in, cmd_len);
    int32_t ex = -1; uint32_t olen = 0; uint64_t ns = 0;
    cudaMemcpyAsync(&ex, &s->dev->exit_out, 4, cudaMemcpyDeviceToHost, s->stream);
    cudaMemcpyAsync(&olen, &s->dev->out_len, 4, cudaMemcpyDeviceToHost, s->stream);
    cudaMemcpyAsync(&ns, &s->dev->gpu_ns, 8, cudaMemcpyDeviceToHost, s->stream);
    cudaStreamSynchronize(s->stream);
    uint32_t cp = olen < out_cap ? olen : out_cap;
    if (cp) cudaMemcpyAsync(out_buf, s->out_mem, cp, cudaMemcpyDeviceToHost, s->stream);
    cudaStreamSynchronize(s->stream);
    if (out_len) *out_len = cp;
    if (exit_code) *exit_code = ex;
    if (gpu_us) *gpu_us = (double)ns / 1000.0;
    return 0;
}

extern "C" int sbx_gpu_export(void *hp, uint8_t *out_buf, uint32_t out_cap, uint32_t *out_len) {
    GpuSession *s = (GpuSession *)hp;
    if (!s) return -1;
    std::lock_guard<std::mutex> lk(s->mu);
    uint32_t cap = out_cap < kMaxOutBuf ? out_cap : kMaxOutBuf;
    k_export_files<<<1, 1, 0, s->stream>>>(s->dev, s->io_out, cap);
    uint32_t olen = 0;
    cudaMemcpyAsync(&olen, &s->dev->out_len, 4, cudaMemcpyDeviceToHost, s->stream);
    cudaStreamSynchronize(s->stream);
    if (olen > cap) olen = cap;
    if (olen) cudaMemcpyAsync(out_buf, s->io_out, olen, cudaMemcpyDeviceToHost, s->stream);
    cudaStreamSynchronize(s->stream);
    if (out_len) *out_len = olen;
    return 0;
}

extern "C" void sbx_gpu_destroy(void *hp) {
    GpuSession *s = (GpuSession *)hp;
    if (!s) return;
    {
        std::lock_guard<std::mutex> lk(s->mu);
        k_wipe_cc<<<1, 1, 0, s->stream>>>(s->dev);
        cudaStreamSynchronize(s->stream);
        cudaStreamDestroy(s->stream);
        cudaFree(s->dev); cudaFree(s->vfs_slab); cudaFree(s->arena_mem);
        cudaFree(s->out_mem); cudaFree(s->io_in); cudaFree(s->io_out); cudaFree(s->pt_scratch);
    }
    delete s;
}

// ---- Confidential Computing Enclave C API (explicit cudaMemcpyAsync DMA only, zero mapped host pointers)

extern "C" int sbx_cc_handshake(void *hp, const uint8_t client_pub32[32], uint8_t gpu_pub32[32], uint8_t salt16[16]) {
    GpuSession *s = (GpuSession *)hp;
    if (!s || !g_drbg_dev) return -1;
    std::lock_guard<std::mutex> lk(s->mu);
    cudaMemcpyAsync(s->io_in, client_pub32, 32, cudaMemcpyHostToDevice, s->stream);
    k_cc_handshake<<<1, 1, 0, s->stream>>>(s->dev, g_drbg_dev, s->io_in, s->io_out);
    uint8_t out48[48]; uint32_t st = 1;
    cudaMemcpyAsync(out48, s->io_out, 48, cudaMemcpyDeviceToHost, s->stream);
    cudaMemcpyAsync(&st, &s->dev->status_out, 4, cudaMemcpyDeviceToHost, s->stream);
    cudaStreamSynchronize(s->stream);
    if (st != 0) return -(int)st;
    memcpy(gpu_pub32, out48, 32);
    memcpy(salt16, out48 + 32, 16);
    return 0;
}

extern "C" int sbx_cc_exec_sealed(void *hp, uint64_t seq, const uint8_t *ct_in, uint32_t ct_len,
                                  const uint8_t tag_in[16], uint8_t *ct_out, uint32_t ct_out_cap,
                                  uint32_t *ct_out_len, uint8_t tag_out[16], double *gpu_us) {
    GpuSession *s = (GpuSession *)hp;
    if (!s || ct_len > kMaxInBuf) return -1;
    std::lock_guard<std::mutex> lk(s->mu);
    if (ct_len) cudaMemcpyAsync(s->io_in, ct_in, ct_len, cudaMemcpyHostToDevice, s->stream);
    cudaMemcpyAsync(s->io_in + ct_len, tag_in, 16, cudaMemcpyHostToDevice, s->stream);
    k_cc_exec_sealed<<<1, 1, 0, s->stream>>>(s->dev, seq, s->io_in, ct_len, s->io_in + ct_len, s->pt_scratch, s->io_out);
    uint32_t st = 1, olen = 0; uint64_t ns = 0;
    cudaMemcpyAsync(&st, &s->dev->status_out, 4, cudaMemcpyDeviceToHost, s->stream);
    cudaMemcpyAsync(&olen, &s->dev->out_len, 4, cudaMemcpyDeviceToHost, s->stream);
    cudaMemcpyAsync(&ns, &s->dev->gpu_ns, 8, cudaMemcpyDeviceToHost, s->stream);
    cudaStreamSynchronize(s->stream);
    if (st != 0) return -(int)st;
    if (olen > ct_out_cap) return -12;
    cudaMemcpyAsync(ct_out, s->io_out, olen, cudaMemcpyDeviceToHost, s->stream);
    cudaMemcpyAsync(tag_out, s->io_out + olen, 16, cudaMemcpyDeviceToHost, s->stream);
    cudaStreamSynchronize(s->stream);
    if (ct_out_len) *ct_out_len = olen;
    if (gpu_us) *gpu_us = (double)ns / 1000.0;
    return 0;
}

extern "C" int sbx_cc_put_sealed(void *hp, uint64_t seq, const uint8_t *ct_in, uint32_t ct_len, const uint8_t tag_in[16]) {
    GpuSession *s = (GpuSession *)hp;
    if (!s || ct_len > kMaxInBuf) return -1;
    std::lock_guard<std::mutex> lk(s->mu);
    cudaMemcpyAsync(s->io_in, ct_in, ct_len, cudaMemcpyHostToDevice, s->stream);
    cudaMemcpyAsync(s->io_in + ct_len, tag_in, 16, cudaMemcpyHostToDevice, s->stream);
    k_cc_put_sealed<<<1, 1, 0, s->stream>>>(s->dev, seq, s->io_in, ct_len, s->io_in + ct_len, s->pt_scratch);
    uint32_t st = 1;
    cudaMemcpyAsync(&st, &s->dev->status_out, 4, cudaMemcpyDeviceToHost, s->stream);
    cudaStreamSynchronize(s->stream);
    return -(int)st;
}

extern "C" int sbx_cc_read_sealed(void *hp, uint64_t seq, const uint8_t *ct_in, uint32_t ct_len,
                                  const uint8_t tag_in[16], uint8_t *ct_out, uint32_t ct_out_cap,
                                  uint32_t *ct_out_len, uint8_t tag_out[16]) {
    GpuSession *s = (GpuSession *)hp;
    if (!s || ct_len > SBX_PATH_MAX) return -1;
    std::lock_guard<std::mutex> lk(s->mu);
    cudaMemcpyAsync(s->io_in, ct_in, ct_len, cudaMemcpyHostToDevice, s->stream);
    cudaMemcpyAsync(s->io_in + ct_len, tag_in, 16, cudaMemcpyHostToDevice, s->stream);
    k_cc_read_sealed<<<1, 1, 0, s->stream>>>(s->dev, seq, s->io_in, ct_len, s->io_in + ct_len, s->pt_scratch, s->io_out);
    uint32_t st = 1, olen = 0;
    cudaMemcpyAsync(&st, &s->dev->status_out, 4, cudaMemcpyDeviceToHost, s->stream);
    cudaMemcpyAsync(&olen, &s->dev->out_len, 4, cudaMemcpyDeviceToHost, s->stream);
    cudaStreamSynchronize(s->stream);
    if (st != 0) return -(int)st;
    if (olen > ct_out_cap) return -12;
    cudaMemcpyAsync(ct_out, s->io_out, olen, cudaMemcpyDeviceToHost, s->stream);
    cudaMemcpyAsync(tag_out, s->io_out + olen, 16, cudaMemcpyDeviceToHost, s->stream);
    cudaStreamSynchronize(s->stream);
    if (ct_out_len) *ct_out_len = olen;
    return 0;
}

// ---- Host-side client crypto helpers (identical RFC 7748 + RFC 8439 primitives for Python/C clients)

extern "C" int sbx_cc_client_keygen(uint8_t priv32[32], uint8_t pub32[32]) {
    int fd = open("/dev/urandom", O_RDONLY);
    if (fd < 0 || read(fd, priv32, 32) != 32) { if (fd >= 0) close(fd); return -1; }
    close(fd);
    NetX25519 w;
    return x25519_base(&w, pub32, priv32) ? 0 : -2;
}

extern "C" int sbx_cc_client_derive(const uint8_t priv32[32], const uint8_t gpu_pub32[32], const uint8_t salt16[16],
                                    uint8_t k_c2g[32], uint8_t k_g2c[32]) {
    NetX25519 w; NetHmac hm; uint8_t shared[32], prk[32];
    if (!x25519(&w, shared, priv32, gpu_pub32)) return -1;
    hkdf_extract(&hm, NH_SHA256, salt16, 16, shared, 32, prk);
    hkdf_expand(&hm, NH_SHA256, prk, 32, (const uint8_t *)"gcpu-cc-c2g", 11, k_c2g, 32);
    hkdf_expand(&hm, NH_SHA256, prk, 32, (const uint8_t *)"gcpu-cc-g2c", 11, k_g2c, 32);
    nc_zero(shared, 32); nc_zero(prk, 32);
    return 0;
}

extern "C" void sbx_cc_client_seal(const uint8_t key32[32], uint8_t dir, uint64_t seq, const uint8_t *aad, uint32_t naad,
                                   const uint8_t *pt, uint32_t len, uint8_t *ct, uint8_t tag16[16]) {
    uint8_t nonce[12];
    nonce[0] = dir; nonce[1] = 0; nonce[2] = 0; nonce[3] = 0;
    for (int i = 0; i < 8; i++) nonce[4 + i] = (uint8_t)(seq >> (8 * i));
    NetCcp ccp;
    chacha_setkey(&ccp.c, key32);
    ccp_crypt(&ccp, nonce, aad, naad, pt, ct, len, false, tag16);
}

extern "C" int sbx_cc_client_open(const uint8_t key32[32], uint8_t dir, uint64_t seq, const uint8_t *aad, uint32_t naad,
                                  const uint8_t *ct, uint32_t len, const uint8_t tag16[16], uint8_t *pt) {
    uint8_t nonce[12], calc[16];
    nonce[0] = dir; nonce[1] = 0; nonce[2] = 0; nonce[3] = 0;
    for (int i = 0; i < 8; i++) nonce[4 + i] = (uint8_t)(seq >> (8 * i));
    NetCcp ccp;
    chacha_setkey(&ccp.c, key32);
    ccp_crypt(&ccp, nonce, aad, naad, ct, pt, len, true, calc);
    if (!nc_ct_eq(calc, tag16, 16)) { nc_zero(pt, len); return -13; }
    return 0;
}
