// agentd-rdma: expose a running agentd region (/dev/shm/<name>) to remote clients over RDMA (RoCE / InfiniBand).
//
//   agentd-rdma --shm NAME [--dev mlx5_1] [--gid-index N] [--listen 127.0.0.1] [--port P]
//
// Registers the agentd control page (AgdCtrl), task ring, and event ring with the RDMA NIC and connects an RC
// queue pair using the same handshake as gcpu-rdma (core/csrc/rdma_common.h). After handshake, remote clients
// submit tasks (RDMA WRITE to task ring + task_tail), cancel tasks (RDMA WRITE to cancel_ids + cancel_tail), and
// poll events (RDMA READ from ev_tail + event ring) directly via the NIC with 0.00 s server CPU (this process can
// be SIGSTOPped after connecting).
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include "rdma_common.h"

#define AGD_MAGIC 0x44474741u   /* 'AGGD' (matches agentd.cu) */
#define AGD_RDMA_MAGIC 0x4152444du /* 'MRDA' */

typedef struct {
    uint32_t magic, version, max_agents, think;
    uint32_t ntask, task_bytes, nev, ev_bytes, njail, jail_bytes, lane, state;
    uint32_t stop, nworkers, gpu_only, pad;
} AgdHdr;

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

static volatile sig_atomic_t g_quit = 0;
static void on_sig(int s) { (void)s; g_quit = 1; }
static void die(const char *m) { fprintf(stderr, "agentd-rdma: %s (%s)\n", m, strerror(errno)); exit(1); }

static int agd_qp_connect(struct ibv_qp *qp, int port, int gid_idx, uint32_t rqpn, uint32_t rpsn,
                          uint32_t lpsn, const uint8_t rgid[16], enum ibv_mtu mtu) {
    struct ibv_qp_attr a;
    memset(&a, 0, sizeof a);
    a.qp_state = IBV_QPS_INIT; a.pkey_index = 0; a.port_num = (uint8_t)port;
    a.qp_access_flags = IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
    if (ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS)) return -1;
    memset(&a, 0, sizeof a);
    a.qp_state = IBV_QPS_RTR; a.path_mtu = mtu; a.dest_qp_num = rqpn; a.rq_psn = rpsn;
    a.max_dest_rd_atomic = 16; a.min_rnr_timer = 12;
    a.ah_attr.is_global = 1; a.ah_attr.port_num = (uint8_t)port;
    memcpy(a.ah_attr.grh.dgid.raw, rgid, 16);
    a.ah_attr.grh.sgid_index = (uint8_t)gid_idx; a.ah_attr.grh.hop_limit = 64;
    if (ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                              IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER)) return -1;
    memset(&a, 0, sizeof a);
    a.qp_state = IBV_QPS_RTS; a.timeout = 14; a.retry_cnt = 7; a.rnr_retry = 7;
    a.sq_psn = lpsn; a.max_rd_atomic = 1;
    return ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                                 IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC);
}

int main(int argc, char **argv) {
    const char *shm = NULL, *dev_want = NULL, *listen_ip = "127.0.0.1";
    int port = 0, gid_idx = -1;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--shm") && i + 1 < argc) shm = argv[++i];
        else if (!strcmp(argv[i], "--dev") && i + 1 < argc) dev_want = argv[++i];
        else if (!strcmp(argv[i], "--gid-index") && i + 1 < argc) gid_idx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--listen") && i + 1 < argc) listen_ip = argv[++i];
        else if (!strcmp(argv[i], "--port") && i + 1 < argc) port = atoi(argv[++i]);
        else { fprintf(stderr, "usage: agentd-rdma --shm NAME [--dev D] [--gid-index N] [--listen IP] [--port P]\n"); return 2; }
    }
    if (!shm) die("--shm NAME is required");

    char path[256];
    snprintf(path, sizeof path, "/dev/shm/%s", shm);
    int fd = open(path, O_RDWR);
    if (fd < 0) die("open /dev/shm/<shm>");
    struct stat st;
    if (fstat(fd, &st) < 0 || st.st_size < 4096) die("fstat shm");
    uint8_t *base = mmap(NULL, (size_t)st.st_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) die("mmap shm");

    AgdHdr *h = (AgdHdr *)base;
    if (h->magic != AGD_MAGIC) die("bad AgdCtrl magic");
    size_t task_off = 4096;
    size_t task_len = (size_t)h->ntask * h->task_bytes;
    size_t ev_off = task_off + task_len;
    size_t ev_len = (size_t)h->nev * h->ev_bytes;
    if (ev_off + ev_len > (size_t)st.st_size) die("region smaller than task+ev rings");

    char devname[64] = {0};
    struct ibv_context *ctx = gcpu_rdma_open(dev_want, devname, sizeof devname);
    if (!ctx) die("no active RDMA device");
    if (gid_idx < 0) gid_idx = gcpu_rdma_pick_gid(devname, 1, ctx);
    if (gid_idx < 0) die("no RoCE v2 GID");
    union ibv_gid gid;
    if (ibv_query_gid(ctx, 1, gid_idx, &gid)) die("ibv_query_gid");
    struct ibv_port_attr pattr;
    if (ibv_query_port(ctx, 1, &pattr)) die("ibv_query_port");

    struct ibv_pd *pd = ibv_alloc_pd(ctx);
    struct ibv_cq *cq = ibv_create_cq(ctx, 16, NULL, NULL, 0);
    if (!pd || !cq) die("alloc pd/cq");

    int rw = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
    int ro = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ;
    struct ibv_mr *mr_ctrl = ibv_reg_mr(pd, base, 4096, rw);
    struct ibv_mr *mr_task = ibv_reg_mr(pd, base + task_off, task_len, rw);
    struct ibv_mr *mr_ev   = ibv_reg_mr(pd, base + ev_off, ev_len, ro);
    if (!mr_ctrl || !mr_task || !mr_ev) die("ibv_reg_mr");

    uint8_t secret[GCPU_RDMA_SECRET];
    int ufd = open("/dev/urandom", O_RDONLY);
    if (ufd < 0 || read(ufd, secret, sizeof secret) != sizeof secret) die("urandom");
    close(ufd);

    int ls = socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in sa; memset(&sa, 0, sizeof sa);
    sa.sin_family = AF_INET; sa.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, listen_ip, &sa.sin_addr) != 1) die("bad --listen");
    if (bind(ls, (struct sockaddr *)&sa, sizeof sa) < 0 || listen(ls, 4) < 0) die("bind/listen");
    socklen_t sl = sizeof sa;
    getsockname(ls, (struct sockaddr *)&sa, &sl);
    port = ntohs(sa.sin_port);

    char ep[280];
    snprintf(ep, sizeof ep, "/dev/shm/%s.rdma", shm);
    int efd = open(ep, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (efd >= 0) {
        char hex[GCPU_RDMA_SECRET * 2 + 1];
        for (int i = 0; i < GCPU_RDMA_SECRET; i++) sprintf(hex + 2 * i, "%02x", secret[i]);
        dprintf(efd, "{\"addr\":\"%s\",\"port\":%d,\"secret\":\"%s\",\"dev\":\"%s\",\"gid\":%d}\n",
                listen_ip, port, hex, devname, gid_idx);
        close(efd);
    }
    fprintf(stderr, "AGENTD_RDMA_READY shm=%s dev=%s gid=%d listen=%s:%d endpoint=%s\n", shm, devname, gid_idx, listen_ip, port, ep);
    fflush(stderr);

    signal(SIGINT, on_sig); signal(SIGTERM, on_sig); signal(SIGPIPE, SIG_IGN);
    struct ibv_qp *active_qp = NULL;
    int active_sock = -1;

    while (!g_quit && !((volatile AgdHdr *)base)->stop) {
        struct pollfd pf[2] = {{ls, POLLIN, 0}, {active_sock, POLLIN, 0}};
        int n = poll(pf, active_sock >= 0 ? 2 : 1, 500);
        if (n <= 0) continue;
        if (active_sock >= 0 && (pf[1].revents & (POLLIN | POLLHUP | POLLERR))) {
            char b[16];
            if (recv(active_sock, b, sizeof b, MSG_DONTWAIT) <= 0) {
                close(active_sock); active_sock = -1;
                if (active_qp) { ibv_destroy_qp(active_qp); active_qp = NULL; }
            }
        }
        if (pf[0].revents & POLLIN) {
            int cs = accept(ls, NULL, NULL);
            if (cs < 0) continue;
            GcpuRdmaHello hi;
            AgdRdmaWelcome w; memset(&w, 0, sizeof w); w.magic = AGD_RDMA_MAGIC;
            if (gcpu_rdma_read_full(cs, &hi, sizeof hi) != 0 || hi.magic != GCPU_RDMA_MAGIC ||
                memcmp(hi.secret, secret, sizeof secret) != 0) {
                w.status = 1; snprintf(w.msg, sizeof w.msg, "bad hello or secret");
                gcpu_rdma_write_full(cs, &w, sizeof w); close(cs); continue;
            }
            if (active_sock >= 0) {
                w.status = 2; snprintf(w.msg, sizeof w.msg, "agentd client already connected");
                gcpu_rdma_write_full(cs, &w, sizeof w); close(cs); continue;
            }
            struct ibv_qp_init_attr qa; memset(&qa, 0, sizeof qa);
            qa.send_cq = cq; qa.recv_cq = cq; qa.qp_type = IBV_QPT_RC;
            qa.cap.max_send_wr = 16; qa.cap.max_recv_wr = 16; qa.cap.max_send_sge = 1; qa.cap.max_recv_sge = 1;
            struct ibv_qp *qp = ibv_create_qp(pd, &qa);
            uint32_t psn = (uint32_t)rand() & 0xffffffu;
            enum ibv_mtu mtu = pattr.active_mtu < (enum ibv_mtu)hi.mtu ? pattr.active_mtu : (enum ibv_mtu)hi.mtu;
            if (!qp || agd_qp_connect(qp, 1, gid_idx, hi.qpn, hi.psn, psn, hi.gid, mtu) != 0) {
                if (qp) ibv_destroy_qp(qp);
                w.status = 3; snprintf(w.msg, sizeof w.msg, "QP connect failed");
                gcpu_rdma_write_full(cs, &w, sizeof w); close(cs); continue;
            }
            w.status = 0; w.qpn = qp->qp_num; w.psn = psn; memcpy(w.gid, gid.raw, 16); w.mtu = (uint32_t)mtu;
            w.ctrl_addr = (uint64_t)(uintptr_t)base; w.ctrl_rkey = mr_ctrl->rkey;
            w.task_addr = (uint64_t)(uintptr_t)(base + task_off); w.task_rkey = mr_task->rkey;
            w.ev_addr   = (uint64_t)(uintptr_t)(base + ev_off);   w.ev_rkey   = mr_ev->rkey;
            w.ntask = h->ntask; w.task_bytes = h->task_bytes; w.nev = h->nev; w.ev_bytes = h->ev_bytes;
            w.max_agents = h->max_agents; w.gpu_only = h->gpu_only;
            gcpu_rdma_write_full(cs, &w, sizeof w);
            active_qp = qp; active_sock = cs;
        }
    }
    if (active_sock >= 0) close(active_sock);
    if (active_qp) ibv_destroy_qp(active_qp);
    close(ls); unlink(ep);
    ibv_dereg_mr(mr_ctrl); ibv_dereg_mr(mr_task); ibv_dereg_mr(mr_ev);
    ibv_destroy_cq(cq); ibv_dealloc_pd(pd); ibv_close_device(ctx);
    munmap(base, (size_t)st.st_size); close(fd);
    return 0;
}
