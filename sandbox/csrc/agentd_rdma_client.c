// libagentd_rdma.so: one-sided RDMA client for agentd-rdma (0.00 s server CPU per task/event).
//
// Connects via TCP to agentd-rdma (secret check + RC QP exchange + registered rkeys for AgdCtrl, task ring, and
// event ring). After handshake, every task submit, cancel, approve, event poll, and stats read executes via
// one-sided RDMA WRITE / READ directly into agentd's mapped pinned memory region.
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

#include "rdma_common.h"

#define AGD_RDMA_MAGIC 0x4152444du /* 'MRDA' */

// AgdCtrl byte offsets (must match sandbox/csrc/agentd.cu & sandbox/py/agentd_host.py)
#define OFF_TASK_TAIL    64u
#define OFF_TASK_HEAD    72u
#define OFF_EV_TAIL      80u
#define OFF_EV_HEAD      88u
#define OFF_CANCEL_TAIL  264u
#define OFF_CANCEL_HEAD  272u
#define OFF_CANCEL_IDS   280u
#define OFF_APPROVE_TAIL 536u
#define OFF_APPROVE_HEAD 544u
#define OFF_APPROVE      552u
#define AGD_EV_HDR       48u

typedef struct {
    uint32_t magic, status;
    uint32_t qpn, psn;
    uint8_t gid[16];
    uint32_t mtu, pad0;
    uint64_t ctrl_addr, task_addr, ev_addr;
    uint32_t ctrl_rkey, task_rkey, ev_rkey, pad1;
    uint32_t ntask, task_bytes, nev, ev_bytes;
    uint32_t max_agents, gpu_only, pad2, pad3;
    char msg[96];
} AgdRdmaWelcome;

typedef struct {
    int sock;
    struct ibv_context *ctx;
    struct ibv_pd *pd;
    struct ibv_cq *cq;
    struct ibv_qp *qp;
    struct ibv_mr *mr;
    uint8_t *buf;
    size_t off_ctrl, off_task, off_ev, off_u64, buf_bytes;
    AgdRdmaWelcome w;
    uint64_t n_writes, n_reads, bytes_written, bytes_read;
    char err[256];
} ARC;

static int fail(ARC *c, const char *m) { snprintf(c->err, sizeof c->err, "%s", m); return -1; }
static int hexval(char ch) {
    return ch >= '0' && ch <= '9' ? ch - '0' : ch >= 'a' && ch <= 'f' ? ch - 'a' + 10
         : ch >= 'A' && ch <= 'F' ? ch - 'A' + 10 : -1;
}

static int wait_cq(ARC *c, int n) {
    struct ibv_wc wc[4];
    struct timespec t0, t;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    while (n > 0) {
        int r = ibv_poll_cq(c->cq, 4, wc);
        if (r < 0) return fail(c, "ibv_poll_cq failed");
        for (int i = 0; i < r; i++) {
            if (wc[i].status != IBV_WC_SUCCESS) {
                snprintf(c->err, sizeof c->err, "RDMA WC error: %s", ibv_wc_status_str(wc[i].status));
                return -1;
            }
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

static int rdma_op(ARC *c, enum ibv_wr_opcode op, void *local, uint32_t len, uint64_t raddr, uint32_t rkey) {
    struct ibv_sge sge = {(uint64_t)(uintptr_t)local, len, c->mr->lkey};
    struct ibv_send_wr wr, *bad = NULL;
    memset(&wr, 0, sizeof wr);
    wr.opcode = op;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.send_flags = IBV_SEND_SIGNALED;
    wr.wr.rdma.remote_addr = raddr;
    wr.wr.rdma.rkey = rkey;
    if (ibv_post_send(c->qp, &wr, &bad) != 0) return fail(c, "ibv_post_send failed");
    if (wait_cq(c, 1) != 0) return -1;
    if (op == IBV_WR_RDMA_WRITE) { c->n_writes++; c->bytes_written += len; }
    else { c->n_reads++; c->bytes_read += len; }
    return 0;
}

const char *agd_rc_error(void *h) { return h ? ((ARC *)h)->err : "no handle"; }

void agd_rc_close(void *h) {
    ARC *c = (ARC *)h;
    if (!c) return;
    if (c->qp) ibv_destroy_qp(c->qp);
    if (c->mr) ibv_dereg_mr(c->mr);
    if (c->cq) ibv_destroy_cq(c->cq);
    if (c->pd) ibv_dealloc_pd(c->pd);
    if (c->ctx) ibv_close_device(c->ctx);
    if (c->sock >= 0) close(c->sock);
    free(c->buf);
    free(c);
}

void *agd_rc_connect(const char *host, int port, const char *secret_hex, const char *dev, int gid_index,
                     char *err, int errlen) {
    ARC *c = (ARC *)calloc(1, sizeof(ARC));
    c->sock = -1;
#define BAIL(m) do { snprintf(err, errlen, "%s", m); agd_rc_close(c); return NULL; } while (0)
    uint8_t secret[GCPU_RDMA_SECRET];
    if (!secret_hex || strlen(secret_hex) != 2 * GCPU_RDMA_SECRET) BAIL("secret must be 64 hex digits");
    for (int i = 0; i < GCPU_RDMA_SECRET; i++) {
        int a = hexval(secret_hex[2 * i]), b = hexval(secret_hex[2 * i + 1]);
        if (a < 0 || b < 0) BAIL("secret must be hex");
        secret[i] = (uint8_t)((a << 4) | b);
    }
    char devname[64] = {0};
    c->ctx = gcpu_rdma_open(dev && *dev ? dev : NULL, devname, sizeof devname);
    if (!c->ctx) BAIL("no RDMA device with active port");
    struct ibv_port_attr pa;
    if (ibv_query_port(c->ctx, 1, &pa)) BAIL("ibv_query_port failed");
    if (gid_index < 0) gid_index = gcpu_rdma_pick_gid(devname, 1, c->ctx);
    union ibv_gid gid;
    if (gid_index < 0 || ibv_query_gid(c->ctx, 1, gid_index, &gid)) BAIL("no usable RoCE/IB GID");
    c->pd = ibv_alloc_pd(c->ctx);
    c->cq = ibv_create_cq(c->ctx, 64, NULL, NULL, 0);
    if (!c->pd || !c->cq) BAIL("alloc pd/cq failed");

    struct ibv_qp_init_attr qa; memset(&qa, 0, sizeof qa);
    qa.send_cq = c->cq; qa.recv_cq = c->cq; qa.qp_type = IBV_QPT_RC; qa.sq_sig_all = 0;
    qa.cap.max_send_wr = 32; qa.cap.max_recv_wr = 1; qa.cap.max_send_sge = 1; qa.cap.max_recv_sge = 1;
    c->qp = ibv_create_qp(c->pd, &qa);
    if (!c->qp) BAIL("ibv_create_qp failed");
    struct ibv_qp_attr a; memset(&a, 0, sizeof a);
    a.qp_state = IBV_QPS_INIT; a.pkey_index = 0; a.port_num = 1; a.qp_access_flags = 0;
    if (ibv_modify_qp(c->qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS))
        BAIL("QP -> INIT failed");

    struct addrinfo hints, *ai = NULL;
    memset(&hints, 0, sizeof hints);
    hints.ai_family = AF_INET; hints.ai_socktype = SOCK_STREAM;
    char ps[16]; snprintf(ps, sizeof ps, "%d", port);
    if (getaddrinfo(host, ps, &hints, &ai) || !ai) BAIL("cannot resolve host");
    c->sock = socket(AF_INET, SOCK_STREAM, 0);
    int rc = connect(c->sock, ai->ai_addr, ai->ai_addrlen);
    freeaddrinfo(ai);
    if (rc) BAIL("cannot connect to agentd-rdma");
    int one = 1;
    setsockopt(c->sock, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    struct timeval tv = {30, 0};
    setsockopt(c->sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);

    GcpuRdmaHello hi; memset(&hi, 0, sizeof hi);
    hi.magic = GCPU_RDMA_MAGIC; hi.version = GCPU_RDMA_VERSION;
    memcpy(hi.secret, secret, sizeof secret);
    hi.qpn = c->qp->qp_num;
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    hi.psn = (uint32_t)(ts.tv_nsec ^ (ts.tv_sec << 7) ^ getpid()) & 0xffffffu;
    memcpy(hi.gid, gid.raw, 16);
    hi.mtu = (uint32_t)pa.active_mtu;
    if (gcpu_rdma_write_full(c->sock, &hi, sizeof hi) || gcpu_rdma_read_full(c->sock, &c->w, sizeof c->w))
        BAIL("handshake failed");
    if (c->w.magic != AGD_RDMA_MAGIC) BAIL("not an agentd-rdma server");
    if (c->w.status) { snprintf(err, errlen, "refused: %s", c->w.msg); agd_rc_close(c); return NULL; }

    memset(&a, 0, sizeof a);
    a.qp_state = IBV_QPS_RTR; a.path_mtu = (enum ibv_mtu)c->w.mtu;
    a.dest_qp_num = c->w.qpn; a.rq_psn = c->w.psn;
    a.max_dest_rd_atomic = 1; a.min_rnr_timer = 12;
    a.ah_attr.is_global = 1; a.ah_attr.port_num = 1;
    memcpy(a.ah_attr.grh.dgid.raw, c->w.gid, 16);
    a.ah_attr.grh.sgid_index = (uint8_t)gid_index; a.ah_attr.grh.hop_limit = 64;
    if (ibv_modify_qp(c->qp, &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                                 IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER))
        BAIL("QP -> RTR failed");
    memset(&a, 0, sizeof a);
    a.qp_state = IBV_QPS_RTS; a.timeout = 14; a.retry_cnt = 7; a.rnr_retry = 7;
    a.sq_psn = hi.psn; a.max_rd_atomic = 16;
    if (ibv_modify_qp(c->qp, &a, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                                 IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC))
        BAIL("QP -> RTS failed");

    c->off_ctrl = 0;
    c->off_u64  = 4096;
    c->off_task = 8192;
    c->off_ev   = c->off_task + (((size_t)c->w.task_bytes + 4095) & ~(size_t)4095);
    c->buf_bytes = c->off_ev + (((size_t)c->w.ev_bytes + 4095) & ~(size_t)4095);
    if (posix_memalign((void **)&c->buf, 4096, c->buf_bytes) != 0) BAIL("alloc staging buffer failed");
    memset(c->buf, 0, c->buf_bytes);
    c->mr = ibv_reg_mr(c->pd, c->buf, c->buf_bytes, IBV_ACCESS_LOCAL_WRITE);
    if (!c->mr) BAIL("ibv_reg_mr staging buffer failed");
#undef BAIL
    return c;
}

void agd_rc_info(void *h, uint32_t out[6]) {
    ARC *c = (ARC *)h;
    out[0] = c->w.ntask; out[1] = c->w.task_bytes;
    out[2] = c->w.nev;   out[3] = c->w.ev_bytes;
    out[4] = c->w.max_agents; out[5] = c->w.gpu_only;
}

int agd_rc_read_ctrl(void *h, void *out_4096) {
    ARC *c = (ARC *)h;
    if (rdma_op(c, IBV_WR_RDMA_READ, c->buf + c->off_ctrl, 4096, c->w.ctrl_addr, c->w.ctrl_rkey) != 0)
        return -1;
    memcpy(out_4096, c->buf + c->off_ctrl, 4096);
    return 0;
}

// Submit one prepared task buffer (bytes 0..len-1, with seq=0 at [0..7]) into slot (seq-1) % ntask,
// then commit seq at slot[0..7] and task_tail = seq at ctrl[OFF_TASK_TAIL].
int agd_rc_submit_slot(void *h, uint64_t seq, const void *buf, uint32_t len) {
    ARC *c = (ARC *)h;
    if (len < 16 || len > c->w.task_bytes) return fail(c, "task length out of bounds");
    uint32_t slot = (uint32_t)((seq - 1) % c->w.ntask);
    uint64_t slot_addr = c->w.task_addr + (uint64_t)slot * c->w.task_bytes;
    memcpy(c->buf + c->off_task, buf, len);
    // 1. Write task header (after seq) + prompt + workspace image
    if (rdma_op(c, IBV_WR_RDMA_WRITE, c->buf + c->off_task + 8, len - 8, slot_addr + 8, c->w.task_rkey) != 0)
        return -1;
    // 2. Write seq into slot[0..7]
    uint64_t *u = (uint64_t *)(c->buf + c->off_u64);
    u[0] = seq;
    if (rdma_op(c, IBV_WR_RDMA_WRITE, &u[0], 8, slot_addr, c->w.task_rkey) != 0)
        return -1;
    // 3. Publish task_tail = seq
    if (rdma_op(c, IBV_WR_RDMA_WRITE, &u[0], 8, c->w.ctrl_addr + OFF_TASK_TAIL, c->w.ctrl_rkey) != 0)
        return -1;
    return 0;
}

int agd_rc_cancel(void *h, uint64_t tail, uint64_t task_id) {
    ARC *c = (ARC *)h;
    uint64_t *u = (uint64_t *)(c->buf + c->off_u64);
    u[0] = task_id;
    u[1] = tail + 1;
    if (rdma_op(c, IBV_WR_RDMA_WRITE, &u[0], 8, c->w.ctrl_addr + OFF_CANCEL_IDS + 8 * (tail % 32), c->w.ctrl_rkey) != 0)
        return -1;
    return rdma_op(c, IBV_WR_RDMA_WRITE, &u[1], 8, c->w.ctrl_addr + OFF_CANCEL_TAIL, c->w.ctrl_rkey);
}

int agd_rc_approve(void *h, uint64_t tail, uint64_t task_id, uint32_t call, uint32_t allow) {
    ARC *c = (ARC *)h;
    uint8_t *p = c->buf + c->off_u64;
    memcpy(p, &task_id, 8);
    memcpy(p + 8, &call, 4);
    memcpy(p + 12, &allow, 4);
    uint64_t next = tail + 1;
    memcpy(p + 16, &next, 8);
    if (rdma_op(c, IBV_WR_RDMA_WRITE, p, 16, c->w.ctrl_addr + OFF_APPROVE + 16 * (tail % 32), c->w.ctrl_rkey) != 0)
        return -1;
    return rdma_op(c, IBV_WR_RDMA_WRITE, p + 16, 8, c->w.ctrl_addr + OFF_APPROVE_TAIL, c->w.ctrl_rkey);
}

// Read one event slot: reads 48-byte AgdEvent header first, checks seq == expect_seq, then reads payload bytes.
// Returns total bytes copied into out_buf (>= 48), 0 if seq != expect_seq (not ready), or -1 on RDMA error.
int agd_rc_read_ev(void *h, uint64_t expect_seq, void *out_buf, uint32_t out_cap) {
    ARC *c = (ARC *)h;
    if (out_cap < AGD_EV_HDR) return fail(c, "out_buf too small");
    uint32_t slot = (uint32_t)((expect_seq - 1) % c->w.nev);
    uint64_t addr = c->w.ev_addr + (uint64_t)slot * c->w.ev_bytes;
    uint8_t *eb = c->buf + c->off_ev;
    if (rdma_op(c, IBV_WR_RDMA_READ, eb, AGD_EV_HDR, addr, c->w.ev_rkey) != 0)
        return -1;
    uint64_t seq = 0;
    memcpy(&seq, eb, 8);
    if (seq != expect_seq) return 0;
    uint32_t plen = 0;
    memcpy(&plen, eb + 40, 4);   // AgdEvent.len is at byte offset 40
    if (plen > c->w.ev_bytes - AGD_EV_HDR) plen = c->w.ev_bytes - AGD_EV_HDR;
    if (AGD_EV_HDR + plen > out_cap) return fail(c, "event exceeds out_cap");
    if (plen > 0) {
        if (rdma_op(c, IBV_WR_RDMA_READ, eb + AGD_EV_HDR, plen, addr + AGD_EV_HDR, c->w.ev_rkey) != 0)
            return -1;
    }
    memcpy(out_buf, eb, AGD_EV_HDR + plen);
    return (int)(AGD_EV_HDR + plen);
}

int agd_rc_set_ev_head(void *h, uint64_t ev_head) {
    ARC *c = (ARC *)h;
    uint64_t *u = (uint64_t *)(c->buf + c->off_u64);
    u[0] = ev_head;
    return rdma_op(c, IBV_WR_RDMA_WRITE, &u[0], 8, c->w.ctrl_addr + OFF_EV_HEAD, c->w.ctrl_rkey);
}

void agd_rc_counters(void *h, uint64_t out[4]) {
    ARC *c = (ARC *)h;
    out[0] = c->n_writes; out[1] = c->n_reads;
    out[2] = c->bytes_written; out[3] = c->bytes_read;
}
