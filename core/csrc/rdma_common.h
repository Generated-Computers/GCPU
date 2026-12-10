// gcpu RDMA transport: shared definitions of the server (gcpu-rdma) and the client library (libgcpu_rdma.so).
//
// The engine's region (/dev/shm/<name>: control page, per-lane request and token rings) lives in pinned host
// memory that the GPU maps. The server registers, per connected client, only that client's lane with the NIC:
//
//   ctrl page            REMOTE_READ   (lane_out: req_head / tok_tail of every lane, heartbeat, state, stats)
//   lane_in[c] (16 B)    REMOTE_WRITE  (the client's req_tail and tok_head)
//   request ring of c    REMOTE_WRITE
//   token ring of c      REMOTE_READ
//
// and connects one RC queue pair to the client. From then on every request and every token moves by one-sided
// RDMA WRITE / READ executed by the NIC: no CPU of the server runs (the server process can be SIGSTOPped, like
// the boot process). The TCP connection only carries the handshake and tells the server when to free the lane.
#pragma once
#include <infiniband/verbs.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#define GCPU_RDMA_MAGIC 0x4d44524eu   /* 'NRDM' */
#define GCPU_RDMA_VERSION 1u
#define GCPU_RDMA_SECRET 32

typedef struct {               // client -> server
    uint32_t magic, version;
    uint8_t secret[GCPU_RDMA_SECRET];
    uint32_t qpn, psn;
    uint8_t gid[16];
    uint32_t mtu, pad;         // client's active path MTU (enum ibv_mtu)
} GcpuRdmaHello;

typedef struct {               // server -> client
    uint32_t magic, status;    // status 0: ok; else an error and msg says why
    uint32_t qpn, psn;
    uint8_t gid[16];
    uint32_t mtu, lane;
    uint64_t ctrl_addr, lane_in_addr, req_addr, tok_addr;   // remote virtual addresses
    uint32_t ctrl_rkey, lane_in_rkey, req_rkey, tok_rkey;
    uint32_t ctrl_bytes, pad;
    uint32_t geom[16];         // GcpuCtrl geometry words (magic ... nlanes)
    uint64_t req_tail, tok_head;   // the lane's positions when it was claimed
    char msg[96];
} GcpuRdmaWelcome;

// Pick the port's RoCE v2 GID with an IPv4-mapped address (sysfs: the gid type is not in rdma-core 28's API).
// Returns the GID index or -1.
static inline int gcpu_rdma_pick_gid(const char *dev, int port, struct ibv_context *ctx) {
    int best = -1;
    for (int i = 0; i < 64; ++i) {
        char p[256], t[64] = {0};
        snprintf(p, sizeof p, "/sys/class/infiniband/%s/ports/%d/gid_attrs/types/%d", dev, port, i);
        FILE *f = fopen(p, "r");
        if (!f) continue;
        const int ok = fgets(t, sizeof t, f) != NULL;
        fclose(f);
        if (!ok) continue;
        union ibv_gid g;
        if (ibv_query_gid(ctx, port, i, &g)) continue;
        int zero = 1;
        for (int k = 0; k < 16; ++k) zero &= g.raw[k] == 0;
        if (zero) continue;
        const int v2 = strstr(t, "RoCE v2") != NULL;
        int v4 = g.raw[10] == 0xff && g.raw[11] == 0xff;
        for (int k = 0; k < 10; ++k) v4 &= g.raw[k] == 0;
        if (v2 && v4) return i;
        if (v2 && best < 0) best = i;
    }
    return best;
}

// First device with an ACTIVE port 1 (or the named one). Returns an open context and the device name.
static inline struct ibv_context *gcpu_rdma_open(const char *want, char *name_out, size_t n) {
    int num = 0;
    struct ibv_device **list = ibv_get_device_list(&num);
    struct ibv_context *ctx = NULL;
    for (int i = 0; list && i < num && !ctx; ++i) {
        const char *nm = ibv_get_device_name(list[i]);
        if (want && *want && strcmp(nm, want) != 0) continue;
        struct ibv_context *c = ibv_open_device(list[i]);
        if (!c) continue;
        struct ibv_port_attr pa;
        if (!ibv_query_port(c, 1, &pa) && pa.state == IBV_PORT_ACTIVE) {
            ctx = c;
            snprintf(name_out, n, "%s", nm);
        } else ibv_close_device(c);
    }
    if (list) ibv_free_device_list(list);
    return ctx;
}

static inline int gcpu_rdma_read_full(int fd, void *buf, size_t n) {
    uint8_t *p = (uint8_t *)buf;
    while (n) {
        const ssize_t r = read(fd, p, n);
        if (r <= 0) return -1;
        p += r; n -= (size_t)r;
    }
    return 0;
}
static inline int gcpu_rdma_write_full(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    while (n) {
        const ssize_t r = write(fd, p, n);
        if (r <= 0) return -1;
        p += r; n -= (size_t)r;
    }
    return 0;
}
