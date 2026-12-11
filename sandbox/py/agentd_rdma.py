"""One-sided RDMA client for agentd (sandbox/csrc/agentd-rdma).

Drop-in replacement for agentd_host.Client over RoCE / InfiniBand:
    c = RdmaAgentClient.from_endpoint("/dev/shm/<agd>.rdma")
    c.submit(task_id, prompt_ids, files, profile="gpu-only")
    evs = c.events()
    c.close()

After the TCP handshake, every submit, cancel, approve, event poll, and stats read runs via one-sided
RDMA WRITE/READ directly against agentd's mapped pinned memory region — 0.00 s server CPU even when
agentd-rdma is SIGSTOPped.
"""
import ctypes
import json
import os
import struct
import threading
import time

from agentd_host import (
    C64,
    DEFAULT_ALLOW,
    EV_HDR,
    EV_KIND,
    PLACE,
    PROFILES,
    STATS,
    TASK_HDR,
    VERDICT,
    ws_image,
)

_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        so = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "csrc", "libagentd_rdma.so")
        L = ctypes.CDLL(so)
        vp, u32, u64, ccp = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_char_p
        L.agd_rc_connect.restype = vp
        L.agd_rc_connect.argtypes = [ccp, ctypes.c_int, ccp, ccp, ctypes.c_int, ccp, ctypes.c_int]
        L.agd_rc_error.restype = ccp
        L.agd_rc_error.argtypes = [vp]
        L.agd_rc_info.argtypes = [vp, ctypes.POINTER(u32)]
        L.agd_rc_read_ctrl.argtypes = [vp, vp]
        L.agd_rc_submit_slot.argtypes = [vp, u64, vp, u32]
        L.agd_rc_cancel.argtypes = [vp, u64, u64]
        L.agd_rc_approve.argtypes = [vp, u64, u64, u32, u32]
        L.agd_rc_read_ev.argtypes = [vp, u64, vp, u32]
        L.agd_rc_set_ev_head.argtypes = [vp, u64]
        L.agd_rc_counters.argtypes = [vp, ctypes.POINTER(u64)]
        L.agd_rc_close.argtypes = [vp]
        _LIB = L
    return _LIB


def read_endpoint(path):
    raw = open(path).read().strip()
    if raw.startswith("{"):
        return json.loads(raw)
    parts = raw.split()
    return dict(addr=parts[0], port=int(parts[1]), secret=parts[2])


class RdmaAgentClient:
    """Remote agentd client over one-sided RDMA. Same interface as agentd_host.Client."""

    def __init__(self, addr, port, secret, dev=None, gid_index=-1):
        L = _lib()
        err = ctypes.create_string_buffer(256)
        h = L.agd_rc_connect(addr.encode(), int(port), secret.encode(), (dev or "").encode(), int(gid_index), err, 256)
        if not h:
            raise ConnectionError(f"agentd-rdma {addr}:{port}: {err.value.decode()}")
        self.L, self.h = L, h
        info = (ctypes.c_uint32 * 6)()
        L.agd_rc_info(h, info)
        self.ntask, self.task_bytes, self.nev, self.ev_bytes, self.max_agents, self.gpu_only = [int(x) for x in info]
        self._ctrl = ctypes.create_string_buffer(4096)
        self._ev = ctypes.create_string_buffer(self.ev_bytes)
        self._lock = threading.Lock()
        self._read_ctrl_locked()
        self.ev_head = self._c64("ev_head")

    @classmethod
    def from_endpoint(cls, path, dev=None, gid_index=-1):
        ep = read_endpoint(path)
        return cls(ep["addr"], ep["port"], ep["secret"], dev=dev if dev is not None else ep.get("dev"),
                   gid_index=gid_index if gid_index >= 0 else ep.get("gid", -1))

    def _err(self):
        return self.L.agd_rc_error(self.h).decode()

    def _read_ctrl_locked(self):
        if self.L.agd_rc_read_ctrl(self.h, self._ctrl) != 0:
            raise RuntimeError(f"RDMA ctrl read failed: {self._err()}")

    def _c64(self, key):
        return struct.unpack_from("<Q", self._ctrl.raw, C64[key])[0]

    def submit(self, task_id, prompt_ids, files, profile="default", allow=DEFAULT_ALLOW, max_new=2048, prefix_len=0,
               skills=None, temperature=0.0, seed=0):
        files = dict(files)
        for name, text in (skills or {}).items():
            files["\x00skills/%s/SKILL.md" % name] = text.encode() if isinstance(text, str) else text
        img = ws_image(files)
        body = struct.pack("<%di" % len(prompt_ids), *prompt_ids) + img
        total = TASK_HDR + len(body)
        assert total <= self.task_bytes, f"task too large ({total} > {self.task_bytes})"
        al = allow.encode()[:1023]
        t_milli = min(0xFFFF, max(0, int(round(float(temperature) * 1000.0))))
        sample = (((int(seed) & 0xFFFF) << 16) | t_milli) if (t_milli or seed) else 0
        hdr = struct.pack("<QQ10IIIIIII", 0, task_id, *PROFILES[profile], max_new, len(prompt_ids), len(img), len(al),
                          prefix_len, sample)
        buf = bytearray(total)
        buf[0:len(hdr)] = hdr
        buf[80:80 + len(al)] = al
        buf[TASK_HDR:TASK_HDR + len(body)] = body
        cbuf = (ctypes.c_char * total).from_buffer(buf)

        with self._lock:
            while True:
                self._read_ctrl_locked()
                tail = self._c64("task_tail")
                head = self._c64("task_head")
                if tail - head < self.ntask:
                    break
                time.sleep(0.01)
            if self.L.agd_rc_submit_slot(self.h, tail + 1, cbuf, total) != 0:
                raise RuntimeError(f"RDMA task submit failed: {self._err()}")

    def cancel(self, task_id):
        with self._lock:
            while True:
                self._read_ctrl_locked()
                tail = self._c64("cancel_tail")
                head = self._c64("cancel_head")
                if tail - head < 32:
                    break
                time.sleep(0.001)
            if self.L.agd_rc_cancel(self.h, tail, int(task_id)) != 0:
                raise RuntimeError(f"RDMA cancel failed: {self._err()}")

    def approve(self, task_id, call, allow):
        with self._lock:
            while True:
                self._read_ctrl_locked()
                tail = self._c64("approve_tail")
                head = self._c64("approve_head")
                if tail - head < 32:
                    break
                time.sleep(0.001)
            if self.L.agd_rc_approve(self.h, tail, int(task_id), int(call), 1 if allow else 0) != 0:
                raise RuntimeError(f"RDMA approve failed: {self._err()}")

    def events(self):
        out = []
        with self._lock:
            self._read_ctrl_locked()
            tail = self._c64("ev_tail")
            moved = False
            while self.ev_head < tail:
                n = self.L.agd_rc_read_ev(self.h, self.ev_head + 1, self._ev, self.ev_bytes)
                if n < 0:
                    raise RuntimeError(f"RDMA event read failed: {self._err()}")
                if n == 0:
                    break
                raw = self._ev.raw[:n]
                seq, task, kind, turn, call, place, verdict, ex, plen, total = struct.unpack_from("<QQIIIIIiII", raw, 0)
                payload = raw[EV_HDR:EV_HDR + plen]
                parent = (task >> 8) & ((1 << 55) - 1) if task >> 63 else None
                out.append(dict(task=parent if parent is not None else task, sub=task if parent is not None else None,
                                kind=EV_KIND.get(kind, kind), turn=turn, call=call, place=PLACE.get(place, place),
                                verdict=VERDICT.get(verdict, verdict), exit=ex, total=total, payload=payload))
                self.ev_head += 1
                moved = True
            if moved:
                if self.L.agd_rc_set_ev_head(self.h, self.ev_head) != 0:
                    raise RuntimeError(f"RDMA ev_head update failed: {self._err()}")
        return out

    def stats(self):
        with self._lock:
            self._read_ctrl_locked()
            raw = self._ctrl.raw
        v = struct.unpack_from("<%dQ" % len(STATS), raw, C64["stat"])
        hb = struct.unpack_from("<Q", raw, C64["heartbeat"])[0]
        return dict(zip(STATS, v), heartbeat=hb)

    def counters(self):
        c = (ctypes.c_uint64 * 4)()
        self.L.agd_rc_counters(self.h, c)
        return dict(writes=int(c[0]), reads=int(c[1]), bytes_written=int(c[2]), bytes_read=int(c[3]))

    def close(self):
        if self.h:
            self.L.agd_rc_close(self.h)
            self.h = None
