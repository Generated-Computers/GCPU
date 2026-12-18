// rvvm Linux layer: a read-only view of GCPU's agent workspace (sandbox/csrc/sbx_vfs.h), so that a guest's
// /workspace and /tmp are the agent's VRAM file system. The structs mirror SbxInode / SbxVfs byte for byte
// (agentd.cu static_asserts the layout); only lookups and directory scans are done here. Writes go to the
// guest's overlay and are committed into the real VFS by agentd after the guest exits.
#pragma once
#include "rv.h"

namespace rv {
namespace lx {

enum : uint32_t { WS_USED = 1, WS_DIR = 2, WS_DEAD = 4 };
enum : uint8_t { WS_TMP_MARK = 0x01 };

struct WsInode {
    uint64_t hash;
    uint64_t data_off;
    uint32_t path_off, path_len;
    uint32_t size, mode, mtime, flags;
    uint32_t child_head, next_sib;
};
struct WsVfs {
    WsInode *ino; uint32_t ino_cap, n_ino;
    uint32_t *htab; uint32_t hcap;
    uint8_t *paths; uint32_t paths_cap, paths_used;
    uint8_t *data; uint64_t data_cap, data_used, data_live;
    uint32_t clock, err, sealed, root_head;
    const uint8_t *base_data;
    uint64_t base_data_len;
    uint32_t ws_nonce;                       // (agentd's; not read here)
};
RV_HD const uint8_t *ws_data(const WsVfs *V, uint32_t idx) {
    const uint64_t off = V->ino[idx].data_off;
    return off < V->base_data_len ? V->base_data + off : V->data + (off - V->base_data_len);
}

RV_HD uint64_t ws_fnv(const uint8_t *s, uint32_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (uint32_t i = 0; i < n; i++) { h ^= s[i]; h *= 0x100000001b3ull; }
    return h ? h : 1;
}
RV_HD uint64_t ws_mix64(uint64_t k) {
    k ^= k >> 33; k *= 0xff51afd7ed558ccdull; k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ull; k ^= k >> 33;
    return k;
}
// inode of a relative workspace path ("" is the root: -2), -1 if absent or deleted
RV_HD int32_t ws_lookup(const WsVfs *V, const uint8_t *p, uint32_t n) {
    if (n == 0) return -2;
    if (!V->hcap) return -1;
    uint64_t h = ws_fnv(p, n);
    uint32_t s = (uint32_t)(ws_mix64(h) & (V->hcap - 1));
    for (uint32_t probe = 0; probe < V->hcap; probe++) {
        uint32_t e = V->htab[s];
        if (!e) return -1;
        const WsInode &I = V->ino[e - 1];
        if (I.hash == h && I.path_len == n) {
            const uint8_t *q = V->paths + I.path_off;
            uint32_t k = 0;
            while (k < n && q[k] == p[k]) k++;
            if (k == n) return (I.flags & WS_DEAD) ? -1 : (int32_t)(e - 1);
        }
        s = (s + 1) & (V->hcap - 1);
    }
    return -1;
}
// Is inode i a direct child of directory d (relative path, n = 0: the workspace root)? Returns the name offset or 0.
RV_HD uint32_t ws_child(const WsVfs *V, uint32_t i, const uint8_t *d, uint32_t nd) {
    const WsInode &I = V->ino[i];
    if ((I.flags & (WS_USED | WS_DEAD)) != WS_USED) return 0;
    const uint8_t *p = V->paths + I.path_off;
    uint32_t n = I.path_len, s = 0;
    if (nd) {
        if (n <= nd + 1 || p[nd] != '/') return 0;
        for (uint32_t k = 0; k < nd; k++) if (p[k] != d[k]) return 0;
        s = nd + 1;
    } else if (n == 0 || p[0] < 0x08) return 0;     // the root lists neither /tmp nor /skills
    for (uint32_t k = s; k < n; k++) if (p[k] == '/') return 0;
    return s ? s : 0xffffffffu;                      // 0xffffffff: name starts at 0
}

}  // namespace lx
}  // namespace rv
