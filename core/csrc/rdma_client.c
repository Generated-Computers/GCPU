// libgcpu_rdma.so: an gcpu client over RDMA (one-sided; the server's CPU does nothing per request or token).
//
// After a TCP handshake with gcpu-rdma (secret check, queue-pair exchange, the lane's registered addresses):
//   append : RDMA WRITE of the request record into the lane's ring slot, then RDMA WRITE of the new req_tail
//            (same queue pair, so in order; the GPU also checks the record's lap tag and checksum)
//   poll   : RDMA WRITE of the client's token head (backpressure), RDMA READ of the lane's (req_head, tok_tail)
//            and RDMA READ of the next token records, in one doorbell; records are used up to the first one
//            whose lap tag or checksum does not match (PCIe may complete the two READs in either order)
// Used from Python by gcpu_core.rdma (ctypes); the request records are built there (gcpu_core.abi.build_record).
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include "abi.h"
#include "rdma_common.h"

#define MAX_WINDOW 1024u
#define MIN_WINDOW 16u

typedef struct {
    int sock;
    struct ibv_context *ctx;
    struct ibv_pd *pd;
    struct ibv_cq *cq;
    struct ibv_qp *qp;
    struct ibv_mr *mr;
    uint8_t *buf;
    size_t off_tok, off_lo, off_misc, off_ctrl, buf_bytes;
    GcpuRdmaWelcome w;
    uint32_t window;                     // token records per READ (adapts to the backlog)
    uint64_t req_tail, tok_head, head_sent, req_head_seen, tok_tail_seen;
    uint64_t n_append, n_poll, n_bytes_read;
    char err[256];
} RC;

static uint32_t fmix32(uint32_t h) { h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13; h *= 0xc2b2ae35u; h ^= h >> 16; return h; }
static int tok_ok(const GcpuTok *t, uint64_t i) {
    const uint32_t w[5] = {(uint32_t)i, (uint32_t)t->req_id, t->index, t->token, t->flags};
    uint32_t s = 0;
    for (uint32_t k = 0; k < 5; ++k) s += fmix32(w[k] ^ (k * 0x9E3779B9u));
    return t->seq == i && fmix32(s) == t->check;
}

static int fail(RC *c, const char *m) { snprintf(c->err, sizeof c->err, "%s", m); return -1; }

static int wait_cq(RC *c, int n) {         // busy-poll n completions (a few microseconds each)
    struct ibv_wc wc[4];
    struct timespec t0, t;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    while (n > 0) {
        const int r = ibv_poll_cq(c->cq, 4, wc);
        if (r < 0) return fail(c, "ibv_poll_cq failed");
        for (int i = 0; i < r; ++i)
            if (wc[i].status != IBV_WC_SUCCESS) {
                snprintf(c->err, sizeof c->err, "work completion error: %s", ibv_wc_status_str(wc[i].status));
                return -1;
            }
        n -= r;
        if (r == 0) {
            clock_gettime(CLOCK_MONOTONIC, &t);
            if ((t.tv_sec - t0.tv_sec) * 1000000000ll + (t.tv_nsec - t0.tv_nsec) > 5000000000ll)
                return fail(c, "RDMA operation timed out");
        }
    }
    return 0;
}

const char *gcpu_rc_error(void *h) { return h ? ((RC *)h)->err : "no handle"; }

void gcpu_rc_close(void *h) {
    RC *c = (RC *)h;
    if (!c) return;
    if (c->qp) ibv_destroy_qp(c->qp);
    if (c->mr) ibv_dereg_mr(c->mr);
    if (c->cq) ibv_destroy_cq(c->cq);
    if (c->pd) ibv_dealloc_pd(c->pd);
    if (c->ctx) ibv_close_device(c->ctx);
    if (c->sock >= 0) close(c->sock);   // the server frees the lane
    free(c->buf);
    free(c);
}

static int hexval(char ch) { return ch >= '0' && ch <= '9' ? ch - '0' : ch >= 'a' && ch <= 'f' ? ch - 'a' + 10 : ch >= 'A' && ch <= 'F' ? ch - 'A' + 10 : -1; }

// Connect to gcpu-rdma at host:port. dev: RDMA device name or NULL/"" (first with an active port); gid_index < 0:
// automatic (RoCE v2, IPv4). Returns a handle, or NULL with the reason in err.
void *gcpu_rc_connect(const char *host, int port, const char *secret_hex, const char *dev, int gid_index, char *err,
                      int errlen) {
    RC *c = (RC *)calloc(1, sizeof(RC));
    c->sock = -1;
    c->window = MIN_WINDOW;
#define BAIL(m) do { snprintf(err, errlen, "%s", m); gcpu_rc_close(c); return NULL; } while (0)
    uint8_t secret[GCPU_RDMA_SECRET];
    if (!secret_hex || strlen(secret_hex) != 2 * GCPU_RDMA_SECRET) BAIL("secret must be 64 hex digits");
    for (int i = 0; i < GCPU_RDMA_SECRET; ++i) {
        const int a = hexval(secret_hex[2 * i]), b = hexval(secret_hex[2 * i + 1]);
        if (a < 0 || b < 0) BAIL("secret must be hex");
        secret[i] = (uint8_t)(a << 4 | b);
    }
    char devname[64] = {0};
    c->ctx = gcpu_rdma_open(dev, devname, sizeof devname);
    if (!c->ctx) BAIL("no RDMA device with an active port");
    struct ibv_port_attr pa;
    if (ibv_query_port(c->ctx, 1, &pa)) BAIL("ibv_query_port failed");
    if (gid_index < 0) gid_index = gcpu_rdma_pick_gid(devname, 1, c->ctx);
    union ibv_gid gid;
    if (gid_index < 0 || ibv_query_gid(c->ctx, 1, gid_index, &gid)) BAIL("no usable GID");
    c->pd = ibv_alloc_pd(c->ctx);
    if (!c->pd) BAIL("ibv_alloc_pd failed");
    c->cq = ibv_create_cq(c->ctx, 64, NULL, NULL, 0);
    if (!c->cq) BAIL("ibv_create_cq failed");
    struct ibv_qp_init_attr qa; memset(&qa, 0, sizeof qa);
    qa.send_cq = c->cq; qa.recv_cq = c->cq; qa.qp_type = IBV_QPT_RC; qa.sq_sig_all = 0;
    qa.cap.max_send_wr = 32; qa.cap.max_recv_wr = 1; qa.cap.max_send_sge = 1; qa.cap.max_recv_sge = 1;
    qa.cap.max_inline_data = 64;
    c->qp = ibv_create_qp(c->pd, &qa);
    if (!c->qp) BAIL("ibv_create_qp failed");
    struct ibv_qp_attr a; memset(&a, 0, sizeof a);
    a.qp_state = IBV_QPS_INIT; a.pkey_index = 0; a.port_num = 1; a.qp_access_flags = 0;
    if (ibv_modify_qp(c->qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS)) BAIL("QP -> INIT failed");

    // handshake
    struct addrinfo hints, *ai = NULL;
    memset(&hints, 0, sizeof hints);
    hints.ai_family = AF_INET; hints.ai_socktype = SOCK_STREAM;
    char ps[16]; snprintf(ps, sizeof ps, "%d", port);
    if (getaddrinfo(host, ps, &hints, &ai) || !ai) BAIL("cannot resolve the server address");
    c->sock = socket(AF_INET, SOCK_STREAM, 0);
    const int rc = connect(c->sock, ai->ai_addr, ai->ai_addrlen);
    freeaddrinfo(ai);
    if (rc) BAIL("cannot connect to gcpu-rdma");
    int one = 1;
    setsockopt(c->sock, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    struct timeval tv = {30, 0};                        // a stopped or wedged server: fail, do not hang
    setsockopt(c->sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    GcpuRdmaHello h; memset(&h, 0, sizeof h);
    h.magic = GCPU_RDMA_MAGIC; h.version = GCPU_RDMA_VERSION;
    memcpy(h.secret, secret, sizeof secret);
    h.qpn = c->qp->qp_num;
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    h.psn = (uint32_t)(ts.tv_nsec ^ (ts.tv_sec << 7) ^ getpid()) & 0xFFFFFF;
    memcpy(h.gid, gid.raw, 16);
    h.mtu = (uint32_t)pa.active_mtu;
    if (gcpu_rdma_write_full(c->sock, &h, sizeof h) || gcpu_rdma_read_full(c->sock, &c->w, sizeof c->w))
        BAIL("handshake failed (no answer from gcpu-rdma within 30 s: is it stopped?)");
    if (c->w.magic != GCPU_RDMA_MAGIC) BAIL("not an gcpu-rdma server");
    if (c->w.status) { snprintf(err, errlen, "refused: %s", c->w.msg); gcpu_rc_close(c); return NULL; }
    if (c->w.geom[1] != GCPU_ABI_VERSION) BAIL("engine ABI version mismatch");

    memset(&a, 0, sizeof a);
    a.qp_state = IBV_QPS_RTR; a.path_mtu = (enum ibv_mtu)c->w.mtu;
    a.dest_qp_num = c->w.qpn; a.rq_psn = c->w.psn; a.max_dest_rd_atomic = 1; a.min_rnr_timer = 12;
    a.ah_attr.is_global = 1; a.ah_attr.port_num = 1;
    memcpy(a.ah_attr.grh.dgid.raw, c->w.gid, 16);
    a.ah_attr.grh.sgid_index = gid_index; a.ah_attr.grh.hop_limit = 64;
    if (ibv_modify_qp(c->qp, &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                                     IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER)) BAIL("QP -> RTR failed");
    memset(&a, 0, sizeof a);
    a.qp_state = IBV_QPS_RTS; a.timeout = 14; a.retry_cnt = 7; a.rnr_retry = 7; a.sq_psn = h.psn; a.max_rd_atomic = 4;
    if (ibv_modify_qp(c->qp, &a, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                                     IBV_QP_MAX_QP_RD_ATOMIC)) BAIL("QP -> RTS failed");

    // local buffer: [request record][token window][lane_out][misc][control page]
    const size_t rec = c->w.geom[3];
    c->off_tok = (rec + 63) & ~(size_t)63;
    c->off_lo = c->off_tok + MAX_WINDOW * sizeof(GcpuTok);
    c->off_misc = c->off_lo + 64;
    c->off_ctrl = c->off_misc + 64;
    c->buf_bytes = (c->off_ctrl + 4096 + 4095) & ~(size_t)4095;
    if (posix_memalign((void **)&c->buf, 4096, c->buf_bytes)) BAIL("out of memory");
    memset(c->buf, 0, c->buf_bytes);
    c->mr = ibv_reg_mr(c->pd, c->buf, c->buf_bytes, IBV_ACCESS_LOCAL_WRITE);
    if (!c->mr) BAIL("ibv_reg_mr failed");
    c->req_tail = c->w.req_tail;
    c->tok_head = c->head_sent = c->w.tok_head;
    c->req_head_seen = c->w.req_tail;
    c->tok_tail_seen = c->w.tok_head;
#undef BAIL
    return c;
}

// geometry: geom[16] (GcpuCtrl words magic..nlanes), pos[2] = (req_tail, tok_head) at connect, lane.
int gcpu_rc_info(void *h, uint32_t *geom, uint64_t *pos, uint32_t *lane) {
    RC *c = (RC *)h;
    memcpy(geom, c->w.geom, sizeof c->w.geom);
    pos[0] = c->w.req_tail; pos[1] = c->w.tok_head;
    *lane = c->w.lane;
    return 0;
}

static void sge_wr(struct ibv_send_wr *wr, struct ibv_sge *sg, void *local, uint32_t len, uint32_t lkey,
                   enum ibv_wr_opcode op, uint64_t raddr, uint32_t rkey, int flags) {
    memset(wr, 0, sizeof *wr);
    sg->addr = (uint64_t)(uintptr_t)local; sg->length = len; sg->lkey = lkey;
    wr->sg_list = sg; wr->num_sge = 1; wr->opcode = op; wr->send_flags = flags;
    wr->wr.rdma.remote_addr = raddr; wr->wr.rdma.rkey = rkey;
}

// Read the lane's (req_head, tok_tail) and the next token records; also sends this client's token head.
// Returns how many new valid records were placed in out (at most max), or -1.
int gcpu_rc_poll(void *h, GcpuTok *out, uint32_t max) {
    RC *c = (RC *)h;
    const uint32_t cap = c->w.geom[4];
    const uint64_t i0 = c->tok_head % cap;
    uint32_t n = c->window;
    if (n > max) n = max;
    if (n > cap - i0) n = (uint32_t)(cap - i0);
    if (n == 0) n = 1;
    struct ibv_send_wr wr[3], *bad = NULL;
    struct ibv_sge sg[3];
    int k = 0;
    if (c->tok_head != c->head_sent) {                       // backpressure: what this client has consumed
        uint64_t *hv = (uint64_t *)(c->buf + c->off_misc);
        *hv = c->tok_head;
        sge_wr(&wr[k], &sg[k], hv, 8, c->mr->lkey, IBV_WR_RDMA_WRITE, c->w.lane_in_addr + 8, c->w.lane_in_rkey, IBV_SEND_INLINE);
        ++k;
    }
    sge_wr(&wr[k], &sg[k], c->buf + c->off_lo, 16, c->mr->lkey, IBV_WR_RDMA_READ,
           c->w.ctrl_addr + offsetof(GcpuCtrl, lane_out) + 16ull * c->w.lane, c->w.ctrl_rkey, 0);
    ++k;
    sge_wr(&wr[k], &sg[k], c->buf + c->off_tok, n * (uint32_t)sizeof(GcpuTok), c->mr->lkey, IBV_WR_RDMA_READ,
           c->w.tok_addr + i0 * sizeof(GcpuTok), c->w.tok_rkey, IBV_SEND_SIGNALED);
    ++k;
    for (int i = 0; i + 1 < k; ++i) wr[i].next = &wr[i + 1];
    if (ibv_post_send(c->qp, wr, &bad)) return fail(c, "ibv_post_send(poll) failed");
    if (wait_cq(c, 1)) return -1;
    c->head_sent = c->tok_head;
    c->n_poll++; c->n_bytes_read += 16 + n * sizeof(GcpuTok);
    const GcpuLaneOut *lo = (const GcpuLaneOut *)(c->buf + c->off_lo);
    c->req_head_seen = lo->req_head;
    c->tok_tail_seen = lo->tok_tail;
    const uint64_t pend = c->tok_tail_seen > c->tok_head ? c->tok_tail_seen - c->tok_head : 0;
    uint32_t avail = pend < n ? (uint32_t)pend : n, got = 0;
    const GcpuTok *t = (const GcpuTok *)(c->buf + c->off_tok);
    while (got < avail && tok_ok(&t[got], c->tok_head + got)) ++got;
    memcpy(out, t, got * sizeof(GcpuTok));
    c->tok_head += got;
    // next window: the remaining backlog (doubling), within [MIN_WINDOW, MAX_WINDOW]
    const uint64_t left = pend - got;
    uint64_t wnd = left > got ? left : got;
    wnd = wnd * 2 < MIN_WINDOW ? MIN_WINDOW : wnd * 2;
    c->window = wnd > MAX_WINDOW ? MAX_WINDOW : (uint32_t)wnd;
    return (int)got;
}

// Append one complete request record (header with lap tag = this lane's req_tail and checksum, then tokens).
int gcpu_rc_append(void *h, const uint32_t *words, uint32_t nwords) {
    RC *c = (RC *)h;
    const uint32_t cap = c->w.geom[2], rec_bytes = c->w.geom[3];
    if (4ull * nwords > rec_bytes || nwords < 32) return fail(c, "record size out of range");
    const uint64_t seq = (uint64_t)words[4] | ((uint64_t)words[5] << 32);
    if (seq != c->req_tail) return fail(c, "record lap tag != this lane's req_tail");
    struct timespec t0, t; clock_gettime(CLOCK_MONOTONIC, &t0);
    while (c->req_tail - c->req_head_seen >= cap) {           // ring full: wait for the GPU to consume
        struct ibv_send_wr wr, *bad = NULL; struct ibv_sge sg;
        sge_wr(&wr, &sg, c->buf + c->off_lo, 16, c->mr->lkey, IBV_WR_RDMA_READ,
               c->w.ctrl_addr + offsetof(GcpuCtrl, lane_out) + 16ull * c->w.lane, c->w.ctrl_rkey, IBV_SEND_SIGNALED);
        if (ibv_post_send(c->qp, &wr, &bad) || wait_cq(c, 1)) return fail(c, "reading req_head failed");
        c->req_head_seen = ((const GcpuLaneOut *)(c->buf + c->off_lo))->req_head;
        if (c->req_tail - c->req_head_seen < cap) break;
        clock_gettime(CLOCK_MONOTONIC, &t);
        if (t.tv_sec - t0.tv_sec > 600) return fail(c, "request ring stayed full");
        struct timespec nap = {0, 50000}; nanosleep(&nap, NULL);
    }
    memcpy(c->buf, words, 4ull * nwords);
    uint64_t *tv = (uint64_t *)(c->buf + c->off_misc + 8);
    *tv = c->req_tail + 1;
    struct ibv_send_wr wr[2], *bad = NULL;
    struct ibv_sge sg[2];
    sge_wr(&wr[0], &sg[0], c->buf, 4u * nwords, c->mr->lkey, IBV_WR_RDMA_WRITE,
           c->w.req_addr + (c->req_tail % cap) * (uint64_t)rec_bytes, c->w.req_rkey, 0);
    sge_wr(&wr[1], &sg[1], tv, 8, c->mr->lkey, IBV_WR_RDMA_WRITE, c->w.lane_in_addr, c->w.lane_in_rkey,
           IBV_SEND_INLINE | IBV_SEND_SIGNALED);
    wr[0].next = &wr[1];
    if (ibv_post_send(c->qp, wr, &bad)) return fail(c, "ibv_post_send(append) failed");
    if (wait_cq(c, 1)) return -1;
    c->req_tail++;
    c->n_append++;
    return 0;
}

// Read the control page (stats, heartbeat, state, every lane's positions) into out (at most bytes).
int gcpu_rc_read_ctrl(void *h, void *out, uint32_t bytes) {
    RC *c = (RC *)h;
    if (bytes > c->w.ctrl_bytes) bytes = c->w.ctrl_bytes;
    struct ibv_send_wr wr, *bad = NULL; struct ibv_sge sg;
    sge_wr(&wr, &sg, c->buf + c->off_ctrl, bytes, c->mr->lkey, IBV_WR_RDMA_READ, c->w.ctrl_addr, c->w.ctrl_rkey,
           IBV_SEND_SIGNALED);
    if (ibv_post_send(c->qp, &wr, &bad) || wait_cq(c, 1)) return fail(c, "reading the control page failed");
    memcpy(out, c->buf + c->off_ctrl, bytes);
    return (int)bytes;
}

// token records published to this lane but not yet returned by gcpu_rc_poll (as of the last poll)
uint64_t gcpu_rc_pending(void *h) {
    RC *c = (RC *)h;
    return c->tok_tail_seen > c->tok_head ? c->tok_tail_seen - c->tok_head : 0;
}

// counters: appends, polls, bytes read, current window
int gcpu_rc_counters(void *h, uint64_t *out) {
    RC *c = (RC *)h;
    out[0] = c->n_append; out[1] = c->n_poll; out[2] = c->n_bytes_read; out[3] = c->window;
    return 0;
}

// Test hooks: the remote addresses / rkeys this client was given, and a raw one-sided READ or WRITE of len bytes
// (from / to the local buffer). Used to show that the NIC refuses anything outside the client's own lane.
int gcpu_rc_remote(void *h, uint64_t *out) {
    RC *c = (RC *)h;
    out[0] = c->w.ctrl_addr; out[1] = c->w.ctrl_rkey; out[2] = c->w.lane_in_addr; out[3] = c->w.lane_in_rkey;
    out[4] = c->w.req_addr; out[5] = c->w.req_rkey; out[6] = c->w.tok_addr; out[7] = c->w.tok_rkey;
    return 0;
}
int gcpu_rc_raw(void *h, int write, uint64_t raddr, uint32_t rkey, uint32_t len) {
    RC *c = (RC *)h;
    if (len > 4096) return fail(c, "raw access too long");
    struct ibv_send_wr wr, *bad = NULL; struct ibv_sge sg;
    sge_wr(&wr, &sg, c->buf + c->off_ctrl, len, c->mr->lkey, write ? IBV_WR_RDMA_WRITE : IBV_WR_RDMA_READ, raddr, rkey,
           IBV_SEND_SIGNALED);
    if (ibv_post_send(c->qp, &wr, &bad)) return fail(c, "ibv_post_send(raw) failed");
    return wait_cq(c, 1);
}
