// gcpu-rdma: expose a running engine's region to remote clients over RDMA (RoCE / InfiniBand).
//
//   gcpu-rdma --shm NAME [--dev mlx5_1] [--gid-index N] [--listen 127.0.0.1] [--port P (default: any free port)]
//
// Writes an endpoint file /dev/shm/NAME.rdma (mode 0600: address, port, per-boot secret) for clients, prints a
// RDMA_READY line, and then only handles connections: per client it claims a free lane (the same rule as local
// clients), registers that lane's memory with the NIC and connects an RC queue pair. Requests and tokens never
// pass through this process: the NIC executes the client's RDMA WRITEs (records, tails) and READs (tokens,
// heads) on its own. When a client's TCP connection closes, its queue pair is destroyed and its lane freed.
// Exits when the engine stops (checked once a second) or on SIGTERM.
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <arpa/inet.h>
#include <time.h>
#include <unistd.h>

#include "abi.h"
#include "rdma_common.h"

#define MAX_CONN GCPU_MAX_CLIENTS

typedef struct {
    int sock, lane;
    struct ibv_qp *qp;
    struct ibv_mr *mr_lane_in, *mr_req, *mr_tok;
} Conn;

static volatile sig_atomic_t g_quit = 0;
static void on_sig(int s) { (void)s; g_quit = 1; }

static struct {
    int shm_fd, port_num, gid_index;
    uint8_t *base;
    size_t bytes;
    GcpuCtrl *ctrl;
    struct ibv_context *ctx;
    struct ibv_pd *pd;
    struct ibv_cq *cq;
    struct ibv_mr *mr_ctrl;
    union ibv_gid gid;
    enum ibv_mtu mtu;
    uint8_t secret[GCPU_RDMA_SECRET];
    Conn conn[MAX_CONN];
    int nconn;
    uint64_t served, refused;
} G;

static void die(const char *m) { fprintf(stderr, "gcpu-rdma: %s (%s)\n", m, strerror(errno)); exit(1); }

static int claim_lane(void) {       // under the region's flock, the same rule as gcpu_core.abi.claim_lane
    flock(G.shm_fd, LOCK_EX);
    int got = -1;
    volatile GcpuCtrl *c = (volatile GcpuCtrl *)G.ctrl;
    for (uint32_t i = 0; i < c->nlanes && got < 0; ++i)
        if (c->lane_in[i].tok_head == GCPU_CLIENT_OFF && c->lane_in[i].req_tail == c->lane_out[i].req_head) got = (int)i;
    if (got >= 0) {
        // two engine iterations first: the one that sees the lane free cancels what its last client left behind
        // (held under the flock: gcpu-rdma serves one connection at a time anyway)
        const uint64_t h0 = c->heartbeat;
        struct timespec t0, t;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        while (c->heartbeat < h0 + 2) {
            clock_gettime(CLOCK_MONOTONIC, &t);
            if (t.tv_sec - t0.tv_sec > 10) { got = -1; break; }   // the engine loop has stopped
            usleep(200);
        }
    }
    if (got >= 0) {
        __atomic_thread_fence(__ATOMIC_ACQUIRE);               // the tail after the heartbeat
        c->lane_locked &= ~(1ull << got);   // no lock is held for it: a stale bit must not mark it as dead
        c->lane_in[got].tok_head = c->lane_out[got].tok_tail;
    }
    flock(G.shm_fd, LOCK_UN);
    return got;
}
static void release_lane(int lane) {
    flock(G.shm_fd, LOCK_EX);
    ((volatile GcpuCtrl *)G.ctrl)->lane_in[lane].tok_head = GCPU_CLIENT_OFF;
    flock(G.shm_fd, LOCK_UN);
}

static void drop(Conn *k) {
    if (k->qp) ibv_destroy_qp(k->qp);
    if (k->mr_lane_in) ibv_dereg_mr(k->mr_lane_in);
    if (k->mr_req) ibv_dereg_mr(k->mr_req);
    if (k->mr_tok) ibv_dereg_mr(k->mr_tok);
    if (k->lane >= 0) release_lane(k->lane);
    if (k->sock >= 0) close(k->sock);
    memset(k, 0, sizeof *k);
    k->sock = -1; k->lane = -1;
}

static int refuse(int s, const char *why) {
    GcpuRdmaWelcome w; memset(&w, 0, sizeof w);
    w.magic = GCPU_RDMA_MAGIC; w.status = 1;
    snprintf(w.msg, sizeof w.msg, "%s", why);
    gcpu_rdma_write_full(s, &w, sizeof w);
    G.refused++;
    return -1;
}

static int handshake(int s, Conn *k) {
    struct timeval tv = {5, 0};
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    GcpuRdmaHello h;
    if (gcpu_rdma_read_full(s, &h, sizeof h)) return -1;
    if (h.magic != GCPU_RDMA_MAGIC || h.version != GCPU_RDMA_VERSION) return refuse(s, "bad hello");
    uint8_t diff = 0;
    for (int i = 0; i < GCPU_RDMA_SECRET; ++i) diff |= h.secret[i] ^ G.secret[i];
    if (diff) return refuse(s, "wrong secret");
    if (((volatile GcpuCtrl *)G.ctrl)->state != GCPU_STATE_RUNNING) return refuse(s, "engine not running");
    k->lane = claim_lane();
    if (k->lane < 0) return refuse(s, "no free lane");
    const GcpuCtrl *c = G.ctrl;
    const int lane = k->lane;
    uint8_t *lane_in = (uint8_t *)&G.ctrl->lane_in[lane];
    uint8_t *req = G.base + c->req_off + (size_t)lane * c->req_cap * c->req_rec_bytes;
    uint8_t *tok = G.base + c->tok_off + (size_t)lane * c->tok_cap * sizeof(GcpuTok);
    k->mr_lane_in = ibv_reg_mr(G.pd, lane_in, sizeof(GcpuLaneIn), IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    k->mr_req = ibv_reg_mr(G.pd, req, (size_t)c->req_cap * c->req_rec_bytes, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    k->mr_tok = ibv_reg_mr(G.pd, tok, (size_t)c->tok_cap * sizeof(GcpuTok), IBV_ACCESS_REMOTE_READ);
    if (!k->mr_lane_in || !k->mr_req || !k->mr_tok) return refuse(s, "ibv_reg_mr failed");

    struct ibv_qp_init_attr qa; memset(&qa, 0, sizeof qa);
    qa.send_cq = G.cq; qa.recv_cq = G.cq; qa.qp_type = IBV_QPT_RC;
    qa.cap.max_send_wr = 1; qa.cap.max_recv_wr = 1; qa.cap.max_send_sge = 1; qa.cap.max_recv_sge = 1;
    k->qp = ibv_create_qp(G.pd, &qa);
    if (!k->qp) return refuse(s, "ibv_create_qp failed");
    struct ibv_qp_attr a; memset(&a, 0, sizeof a);
    a.qp_state = IBV_QPS_INIT; a.pkey_index = 0; a.port_num = G.port_num;
    a.qp_access_flags = IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
    if (ibv_modify_qp(k->qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS))
        return refuse(s, "QP -> INIT failed");
    const uint32_t psn = (uint32_t)rand() & 0xFFFFFF;
    memset(&a, 0, sizeof a);
    a.qp_state = IBV_QPS_RTR;
    a.path_mtu = (enum ibv_mtu)(h.mtu < (uint32_t)G.mtu ? h.mtu : (uint32_t)G.mtu);
    a.dest_qp_num = h.qpn; a.rq_psn = h.psn;
    a.max_dest_rd_atomic = 16; a.min_rnr_timer = 12;
    a.ah_attr.is_global = 1; a.ah_attr.port_num = G.port_num;
    memcpy(a.ah_attr.grh.dgid.raw, h.gid, 16);
    a.ah_attr.grh.sgid_index = G.gid_index; a.ah_attr.grh.hop_limit = 64;
    if (ibv_modify_qp(k->qp, &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                                     IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER))
        return refuse(s, "QP -> RTR failed");
    memset(&a, 0, sizeof a);
    a.qp_state = IBV_QPS_RTS; a.timeout = 14; a.retry_cnt = 7; a.rnr_retry = 7; a.sq_psn = psn; a.max_rd_atomic = 1;
    if (ibv_modify_qp(k->qp, &a, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                                     IBV_QP_MAX_QP_RD_ATOMIC))
        return refuse(s, "QP -> RTS failed");

    GcpuRdmaWelcome w; memset(&w, 0, sizeof w);
    w.magic = GCPU_RDMA_MAGIC; w.status = 0;
    w.qpn = k->qp->qp_num; w.psn = psn;
    memcpy(w.gid, G.gid.raw, 16);
    w.mtu = (uint32_t)(h.mtu < (uint32_t)G.mtu ? h.mtu : (uint32_t)G.mtu);
    w.lane = (uint32_t)lane;
    w.ctrl_addr = (uint64_t)(uintptr_t)G.ctrl; w.ctrl_rkey = G.mr_ctrl->rkey; w.ctrl_bytes = (uint32_t)sizeof(GcpuCtrl);
    w.lane_in_addr = (uint64_t)(uintptr_t)lane_in; w.lane_in_rkey = k->mr_lane_in->rkey;
    w.req_addr = (uint64_t)(uintptr_t)req; w.req_rkey = k->mr_req->rkey;
    w.tok_addr = (uint64_t)(uintptr_t)tok; w.tok_rkey = k->mr_tok->rkey;
    memcpy(w.geom, G.ctrl, sizeof w.geom);
    w.req_tail = ((volatile GcpuCtrl *)G.ctrl)->lane_in[lane].req_tail;
    w.tok_head = ((volatile GcpuCtrl *)G.ctrl)->lane_in[lane].tok_head;
    snprintf(w.msg, sizeof w.msg, "lane %d", lane);
    if (gcpu_rdma_write_full(s, &w, sizeof w)) return -1;
    G.served++;
    return 0;
}

int main(int argc, char **argv) {
    const char *shm = NULL, *dev = NULL, *listen_addr = "127.0.0.1", *endpoint = NULL;
    int tcp_port = 0;
    G.port_num = 1; G.gid_index = -1;
    for (int i = 1; i < argc; ++i) {
        const char *k = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(k, "--shm") && v) shm = v, ++i;
        else if (!strcmp(k, "--dev") && v) dev = v, ++i;
        else if (!strcmp(k, "--gid-index") && v) G.gid_index = atoi(v), ++i;
        else if (!strcmp(k, "--listen") && v) listen_addr = v, ++i;
        else if (!strcmp(k, "--port") && v) tcp_port = atoi(v), ++i;
        else if (!strcmp(k, "--endpoint") && v) endpoint = v, ++i;
        else { fprintf(stderr, "usage: gcpu-rdma --shm NAME [--dev D] [--gid-index N] [--listen ADDR] [--port P] [--endpoint FILE]\n"); return 2; }
    }
    if (!shm) { fprintf(stderr, "gcpu-rdma: --shm is required\n"); return 2; }
    char path[256], epath[300];
    snprintf(path, sizeof path, "/dev/shm/%s", shm[0] == '/' ? shm + 1 : shm);
    snprintf(epath, sizeof epath, "%s", endpoint ? endpoint : path);
    if (!endpoint) strncat(epath, ".rdma", sizeof epath - strlen(epath) - 1);

    // the engine's region (wait for RUNNING)
    for (int t = 0;; ++t) {
        G.shm_fd = open(path, O_RDWR);
        struct stat st;
        if (G.shm_fd >= 0 && !fstat(G.shm_fd, &st) && st.st_size >= 4096) {
            G.bytes = (size_t)st.st_size;
            break;
        }
        if (G.shm_fd >= 0) close(G.shm_fd);
        if (t > 6000) die("no engine region");
        usleep(100000);
    }
    G.base = (uint8_t *)mmap(NULL, G.bytes, PROT_READ | PROT_WRITE, MAP_SHARED, G.shm_fd, 0);
    if (G.base == MAP_FAILED) die("mmap");
    G.ctrl = (GcpuCtrl *)G.base;
    for (int t = 0; ((volatile GcpuCtrl *)G.ctrl)->magic != GCPU_MAGIC || ((volatile GcpuCtrl *)G.ctrl)->state != GCPU_STATE_RUNNING; ++t) {
        if (t > 6000) die("engine did not reach RUNNING");
        usleep(100000);
    }
    if (G.ctrl->version != GCPU_ABI_VERSION) { fprintf(stderr, "gcpu-rdma: engine ABI %u != %u\n", G.ctrl->version, GCPU_ABI_VERSION); return 1; }

    // NIC: device, port, GID, protection domain, the read-only control page
    char devname[64] = {0};
    G.ctx = gcpu_rdma_open(dev, devname, sizeof devname);
    if (!G.ctx) die("no RDMA device with an active port");
    struct ibv_port_attr pa;
    if (ibv_query_port(G.ctx, G.port_num, &pa)) die("ibv_query_port");
    G.mtu = pa.active_mtu;
    if (G.gid_index < 0) G.gid_index = gcpu_rdma_pick_gid(devname, G.port_num, G.ctx);
    if (G.gid_index < 0 || ibv_query_gid(G.ctx, G.port_num, G.gid_index, &G.gid)) die("no usable GID");
    G.pd = ibv_alloc_pd(G.ctx);
    G.cq = G.pd ? ibv_create_cq(G.ctx, 16, NULL, NULL, 0) : NULL;
    if (!G.cq) die("pd/cq");
    G.mr_ctrl = ibv_reg_mr(G.pd, G.ctrl, sizeof(GcpuCtrl), IBV_ACCESS_REMOTE_READ);
    if (!G.mr_ctrl) die("ibv_reg_mr(ctrl)");

    // listener and endpoint file (the secret authorizes connections; the file is readable by this user only)
    int ls = socket(AF_INET, SOCK_STREAM, 0), one = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in sa; memset(&sa, 0, sizeof sa);
    sa.sin_family = AF_INET; sa.sin_port = htons((uint16_t)tcp_port);
    if (inet_pton(AF_INET, listen_addr, &sa.sin_addr) != 1) die("bad --listen address");
    if (bind(ls, (struct sockaddr *)&sa, sizeof sa) || listen(ls, 64)) die("bind/listen");
    socklen_t sl = sizeof sa;
    if (getsockname(ls, (struct sockaddr *)&sa, &sl)) die("getsockname");
    tcp_port = ntohs(sa.sin_port);                       // the port actually bound (--port 0: any free one)
    int ur = open("/dev/urandom", O_RDONLY);
    if (ur < 0 || gcpu_rdma_read_full(ur, G.secret, sizeof G.secret)) die("urandom");
    close(ur);
    srand((unsigned)(G.secret[0] | G.secret[1] << 8 | G.secret[2] << 16) ^ (unsigned)getpid());
    char hex[2 * GCPU_RDMA_SECRET + 1];
    for (int i = 0; i < GCPU_RDMA_SECRET; ++i) sprintf(hex + 2 * i, "%02x", G.secret[i]);
    char gids[64];
    inet_ntop(AF_INET6, G.gid.raw, gids, sizeof gids);
    int ef = open(epath, O_CREAT | O_TRUNC | O_WRONLY, 0600);
    if (ef < 0) die("endpoint file");
    dprintf(ef, "{\"addr\": \"%s\", \"port\": %d, \"secret\": \"%s\", \"shm\": \"%s\", \"server_dev\": \"%s\", \"server_gid\": \"%s\"}\n",
            listen_addr, tcp_port, hex, shm, devname, gids);
    close(ef);
    signal(SIGTERM, on_sig); signal(SIGINT, on_sig); signal(SIGPIPE, SIG_IGN);
    printf("{\"event\": \"RDMA_READY\", \"pid\": %d, \"dev\": \"%s\", \"port_num\": %d, \"gid_index\": %d, \"gid\": \"%s\", "
           "\"mtu\": %d, \"listen\": \"%s\", \"port\": %d, \"endpoint\": \"%s\", \"lanes\": %u}\n",
           getpid(), devname, G.port_num, G.gid_index, gids, 128 << G.mtu, listen_addr, tcp_port, epath, G.ctrl->nlanes);
    fflush(stdout);

    for (int i = 0; i < MAX_CONN; ++i) { G.conn[i].sock = -1; G.conn[i].lane = -1; }
    // connections only: blocks in poll() (no CPU) between connects and disconnects
    while (!g_quit) {
        struct pollfd pf[MAX_CONN + 1];
        int idx[MAX_CONN + 1], n = 0;
        pf[n].fd = ls; pf[n].events = POLLIN; idx[n++] = -1;
        for (int i = 0; i < MAX_CONN; ++i)
            if (G.conn[i].sock >= 0) { pf[n].fd = G.conn[i].sock; pf[n].events = POLLIN; idx[n++] = i; }
        const int r = poll(pf, n, 1000);
        if (r < 0 && errno != EINTR) die("poll");
        if (((volatile GcpuCtrl *)G.ctrl)->state == GCPU_STATE_STOPPED) break;
        if (r <= 0) continue;
        for (int j = 1; j < n; ++j) {
            if (!(pf[j].revents & (POLLIN | POLLHUP | POLLERR))) continue;
            char b[64];
            const ssize_t got = recv(pf[j].fd, b, sizeof b, 0);
            if (got <= 0) drop(&G.conn[idx[j]]);        // the client went away: free its lane
        }
        if (pf[0].revents & POLLIN) {
            const int s = accept(ls, NULL, NULL);
            if (s < 0) continue;
            setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
            int slot = -1;
            for (int i = 0; i < MAX_CONN && slot < 0; ++i) if (G.conn[i].sock < 0) slot = i;
            if (slot < 0) { refuse(s, "too many connections"); close(s); continue; }
            Conn *k = &G.conn[slot];
            k->sock = s; k->lane = -1;
            if (handshake(s, k)) drop(k);
            else {
                struct timeval tv = {0, 0};
                setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
                fprintf(stderr, "gcpu-rdma: client on lane %d (qpn %u)\n", k->lane, k->qp->qp_num);
            }
        }
    }
    for (int i = 0; i < MAX_CONN; ++i) if (G.conn[i].sock >= 0) drop(&G.conn[i]);
    unlink(epath);
    printf("{\"event\": \"RDMA_STOPPED\", \"served\": %llu, \"refused\": %llu}\n", (unsigned long long)G.served,
           (unsigned long long)G.refused);
    return 0;
}
