// npyvm_mps.h - shared /dev/shm bridge layout between agentd (npyvm.cu) and the MPS-isolated npyvm-mps process.
// Both processes map the same /dev/shm/<name> file with cudaHostRegisterMapped / CU_MEMHOSTREGISTER_DEVICEMAP.
// No CUDA VRAM pointer ever crosses processes: each side derives its own device pointer from (dev_base + offset).
//
// A call (PyJob in the bridge), besides what pyvm_abi.h says:
//   t_end   in: the %globaltimer time the call must end by (0: its instruction budget alone), the caller may move it
//           forward while the call runs; out: when it ended
//   pad     0: not started; 1..5: where the bridge kernel is with it (4: running)
#pragma once
#include <stddef.h>
#include <stdint.h>

#define NPY_STACK (256u << 10)   // bytes of stack per GPU thread (nested imports take about 3.5 KiB per level)

// PyCtl fields that the bridge does not need otherwise:
#define NPY_MPS_ENDED brk_lo     // why the bridge kernel ended (NPY_MPS_STUCK: a call cannot be interrupted; 0: stop)
#define NPY_MPS_GONE  brk_hi     // python3 could not be restarted: calls fail at once
enum : uint32_t { NPY_MPS_STUCK = 1 };

enum : size_t {
    NPY_MPS_CTL_OFF    = 0,
    NPY_MPS_JOBS_OFF   = 4096,
    NPY_MPS_SLOTS_OFF  = 65536,      // up to 64 PyJob structs fit easily in 60 KiB
    NPY_MPS_REQ_CAP    = 64u << 10,  // 64 KiB
    NPY_MPS_IN_CAP     = 4u << 20,   // 4 MiB
    NPY_MPS_OUT_CAP    = 1u << 20,   // 1 MiB x 2 (stdout + stderr)
    NPY_MPS_WS_CAP     = 8u << 20,   // 8 MiB serialized VFS input
    NPY_MPS_OV_CAP     = 8u << 20,   // 8 MiB serialized overlay output
};

static inline size_t npy_mps_slot_stride() {
    size_t s = NPY_MPS_REQ_CAP + NPY_MPS_IN_CAP + 2 * NPY_MPS_OUT_CAP + NPY_MPS_WS_CAP + NPY_MPS_OV_CAP;
    return (s + 4095u) & ~size_t(4095);
}

static inline size_t npy_mps_total_bytes(uint32_t nslots) {
    return NPY_MPS_SLOTS_OFF + (size_t)nslots * npy_mps_slot_stride();
}

static inline size_t npy_mps_req_off(uint32_t k)  { return NPY_MPS_SLOTS_OFF + (size_t)k * npy_mps_slot_stride(); }
static inline size_t npy_mps_in_off(uint32_t k)   { return npy_mps_req_off(k) + NPY_MPS_REQ_CAP; }
static inline size_t npy_mps_out0_off(uint32_t k) { return npy_mps_in_off(k) + NPY_MPS_IN_CAP; }
static inline size_t npy_mps_out1_off(uint32_t k) { return npy_mps_out0_off(k) + NPY_MPS_OUT_CAP; }
static inline size_t npy_mps_ws_off(uint32_t k)   { return npy_mps_out1_off(k) + NPY_MPS_OUT_CAP; }
static inline size_t npy_mps_ov_off(uint32_t k)   { return npy_mps_ws_off(k) + NPY_MPS_WS_CAP; }
