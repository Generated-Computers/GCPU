"""gcpu client over RDMA: the same interface as gcpu_core.abi.Client, for clients on other machines.

    c = RdmaClient.from_endpoint("/dev/shm/gcpu0.rdma")    # written by gcpu-rdma (address, port, secret)
    c.submit(1, token_ids, 64, eos=[...]); records = c.poll(); c.close()

Every request and token moves by one-sided RDMA (the NIC writes request records into this client's lane of the
engine's region and reads its tokens), so the server's CPU does nothing per request or per token. Needs
libibverbs and an RDMA NIC (RoCE or InfiniBand) on both sides; no CUDA, no torch.
"""
import ctypes
import json
import os
import threading

import numpy as np

from . import abi

_LIB = None


def lib():
    global _LIB
    if _LIB is None:
        L = ctypes.CDLL(os.path.join(os.path.dirname(__file__), "libgcpu_rdma.so"))
        vp, u32, u64 = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64
        L.gcpu_rc_connect.restype = vp
        L.gcpu_rc_connect.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int,
                                      ctypes.c_char_p, ctypes.c_int]
        L.gcpu_rc_error.restype = ctypes.c_char_p
        L.gcpu_rc_error.argtypes = [vp]
        L.gcpu_rc_info.argtypes = [vp, ctypes.POINTER(u32), ctypes.POINTER(u64), ctypes.POINTER(u32)]
        L.gcpu_rc_poll.argtypes = [vp, vp, u32]
        L.gcpu_rc_append.argtypes = [vp, vp, u32]
        L.gcpu_rc_read_ctrl.argtypes = [vp, vp, u32]
        L.gcpu_rc_pending.restype = u64
        L.gcpu_rc_pending.argtypes = [vp]
        L.gcpu_rc_counters.argtypes = [vp, ctypes.POINTER(u64)]
        L.gcpu_rc_close.argtypes = [vp]
        L.gcpu_rc_remote.argtypes = [vp, ctypes.POINTER(u64)]
        L.gcpu_rc_raw.argtypes = [vp, ctypes.c_int, u64, u32, u32]
        _LIB = L
    return _LIB


def read_endpoint(path):
    with open(path) as f:
        return json.load(f)


class RdmaClient(abi.ClientAPI):
    """One lane of a remote engine, reached through gcpu-rdma. Thread-safe (one lock around the queue pair)."""

    def __init__(self, addr, port, secret, dev=None, gid_index=-1):
        L = lib()
        err = ctypes.create_string_buffer(256)
        h = L.gcpu_rc_connect(addr.encode(), int(port), secret.encode(), (dev or "").encode(), int(gid_index), err, 256)
        if not h:
            raise ConnectionError(f"gcpu-rdma {addr}:{port}: {err.value.decode()}")
        self.L, self.h = L, h
        geom, pos, lane = (ctypes.c_uint32 * 16)(), (ctypes.c_uint64 * 2)(), ctypes.c_uint32()
        L.gcpu_rc_info(h, geom, pos, ctypes.byref(lane))
        g = dict(zip(abi.GEOM, list(geom)))
        del g["magic"], g["version"]
        g["lane"] = self.lane = lane.value
        self.geom = g
        self.req_tail = int(pos[0])
        self._out = np.zeros(1024, dtype=abi.TOK_DTYPE)
        self._ctrl = np.zeros(abi.CTRL_BYTES // 8, dtype=np.uint64)
        self._lock = threading.Lock()

    @classmethod
    def from_endpoint(cls, path, **kw):
        ep = read_endpoint(path)
        return cls(ep["addr"], ep["port"], ep["secret"], **kw)

    def _err(self):
        return self.L.gcpu_rc_error(self.h).decode()

    def _append(self, header_words, tokens):
        with self._lock:
            rec = abi.build_record(header_words, tokens, self.req_tail)
            if self.L.gcpu_rc_append(self.h, rec.ctypes.data, len(rec)) != 0:
                raise RuntimeError(f"RDMA append failed: {self._err()}")
            self.req_tail += 1

    def poll(self):
        """Return new token records [(req_id, index, token, flags)] (one RDMA round trip, more if a backlog)."""
        out = []
        with self._lock:
            while True:
                n = self.L.gcpu_rc_poll(self.h, self._out.ctypes.data, len(self._out))
                if n < 0:
                    raise RuntimeError(f"RDMA poll failed: {self._err()}")
                if n:
                    r = self._out[:n]
                    out += list(zip(r["req_id"].tolist(), r["index"].tolist(), r["token"].tolist(), r["flags"].tolist()))
                if n == 0 or self.L.gcpu_rc_pending(self.h) == 0:
                    return out

    def stats(self):
        with self._lock:
            if self.L.gcpu_rc_read_ctrl(self.h, self._ctrl.ctypes.data, abi.CTRL_BYTES) < 0:
                raise RuntimeError(f"RDMA read failed: {self._err()}")
        u64, u32 = self._ctrl, self._ctrl.view(np.uint32)
        s = u64[abi.OFF["stat"] // 8: abi.OFF["stat"] // 8 + len(abi.STATS)]
        return self._stats_dict(s, u64[abi.OFF["heartbeat"] // 8], u32[abi.OFF["state"] // 4])

    def counters(self):
        c = (ctypes.c_uint64 * 4)()
        self.L.gcpu_rc_counters(self.h, c)
        return dict(appends=c[0], polls=c[1], bytes_read=c[2], window=c[3])

    def remote(self):
        """Test hook: the remote regions this client may access: {name: (addr, rkey)}."""
        o = (ctypes.c_uint64 * 8)()
        self.L.gcpu_rc_remote(self.h, o)
        return dict(ctrl=(o[0], o[1]), lane_in=(o[2], o[3]), req=(o[4], o[5]), tok=(o[6], o[7]))

    def raw(self, write, addr, rkey, length):
        """Test hook: one raw RDMA READ/WRITE. Returns None on success, else the error (the QP is then unusable)."""
        with self._lock:
            rc = self.L.gcpu_rc_raw(self.h, int(write), int(addr), int(rkey), int(length))
        return None if rc == 0 else self._err()

    def stop_engine(self):
        raise PermissionError("an RDMA client cannot stop the engine (its control page is read-only); stop it locally")

    def close(self):
        if self.h:
            self.L.gcpu_rc_close(self.h)
            self.h = None
