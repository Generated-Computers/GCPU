"""Shared-memory ABI (mirror of csrc/abi.h) and a dependency-free client.

A client needs only numpy and mmap: no CUDA, no torch, no engine library. Each client owns one lane of the
region: a request ring it alone writes and a token ring only its requests' tokens go to (so a client needs no
locks or atomics, and remote clients can use one-sided RDMA: gcpu_core.rdma.RdmaClient, same interface).

Agents: submit(..., park=True) keeps the request's KV on the GPU when its turn ends (a stop token or max_new;
the last record has TOK_FINAL | TOK_PARKED). resume(req_id, tool_tokens, max_new) appends tokens to its context
and starts the next turn with a prefill of only those tokens. cancel(req_id) ends a request in any state.
"""
import errno
import fcntl
import mmap
import os
import struct
import threading
import time

import numpy as np

MAGIC, ABI_VERSION, REQ_MAGIC = 0x55504347, 7, 0x51455247   # 'GCPU', ABI 7, 'GREQ'
REQ_SUBMIT, REQ_CANCEL, REQ_RESUME = 1, 2, 3
REQF_PARK = 1
TOK_FINAL, TOK_EOS, TOK_LENGTH, TOK_CANCELLED, TOK_REJECTED, TOK_PARKED = 1, 2, 4, 8, 16, 32
REJECT_BAD_RECORD, REJECT_TOO_LONG, REJECT_NO_CAPACITY, REJECT_NOT_PARKED, REJECT_DUPLICATE = 1, 2, 3, 4, 5
REJECT_LANE_CLOSED = 6
STATE_BOOTING, STATE_RUNNING, STATE_STOPPED = 0, 1, 2
MAX_LANES, MAX_EOS, CLIENT_OFF = 64, 8, 0xFFFFFFFFFFFFFFFF
REQ_HEADER_WORDS, REQ_CHECK_WORDS = 32, 24
STATS = ["iters", "idle_iters", "decode_steps", "decode_rows", "decode_pad_rows", "mixed_steps", "prefill_tokens",
         "mixed_pad_tokens", "admitted", "finished", "rejected", "cancelled", "kv_free_blocks", "active",
         "backpressure_waits", "sched_gpu_ns", "mixed_decode_rows", "mixed_prefill_rows", "sched_busy_ns", "sample_ns",
         "ph_book_ns", "ph_admit_ns", "ph_choose_ns", "ph_write_ns",
         "resumed", "parked", "waiting", "kv_cached_blocks", "prefix_query_tokens", "prefix_hit_tokens",
         "cache_inserts", "cache_dedups", "cache_evictions", "preemptions", "deadline_misses", "ph_cache_ns",
         "coalesce_holds", "planned_steps", "pad_fill_tokens", "record_waits",
         "verify_steps", "draft_tokens", "accepted_tokens", "tp_wait_ns", "step_ns", "draft_ns",
         "verify_cap_sum", "verify_room_clamps", "verify_nodraft_rows"] + \
        ["pos_tried_%d" % j for j in range(8)] + ["pos_acc_%d" % j for j in range(8)] + ["ph_decide_ns", "ph_sel_ns"]
GEOM = ("magic", "version", "req_cap", "req_rec_bytes", "tok_cap", "tok_rec_bytes", "req_off", "tok_off", "max_prompt",
        "vocab", "max_model_len", "nslots", "block_size", "nblocks", "prefix_cache", "nlanes")

# GcpuCtrl byte offsets (checked against the C layout by tests/test_abi.py). Lane c: lane_in + 16c holds
# (req_tail, tok_head), client-written; lane_out + 16c holds (req_head, tok_tail), GPU-written.
OFF = dict({k: 4 * i for i, k in enumerate(GEOM)}, stop=64, lane_locked=72, lane_in=128, lane_out=128 + 16 * MAX_LANES,
           heartbeat=128 + 32 * MAX_LANES, state=136 + 32 * MAX_LANES, stat=144 + 32 * MAX_LANES)
CTRL_BYTES = OFF["stat"] + 8 * len(STATS)
TOK_DTYPE = np.dtype([("seq", "<u8"), ("req_id", "<u8"), ("index", "<u4"), ("token", "<u4"), ("flags", "<u4"),
                      ("check", "<u4")])
_M = np.uint64(0xFFFFFFFF)


def _fmix32(h):
    h = np.asarray(h, dtype=np.uint64) & _M
    h ^= h >> np.uint64(16); h = (h * np.uint64(0x85EBCA6B)) & _M
    h ^= h >> np.uint64(13); h = (h * np.uint64(0xC2B2AE35)) & _M
    h ^= h >> np.uint64(16)
    return h


def check_words(words):
    """gcpu_check: fmix32(sum_i fmix32(w_i ^ (i * 0x9E3779B9))) mod 2^32 (position-sensitive, parallel on GPU)."""
    w = np.asarray(words, dtype=np.uint64)
    i = np.arange(len(w), dtype=np.uint64)
    terms = _fmix32(w ^ ((i * np.uint64(0x9E3779B9)) & _M))
    return int(_fmix32(np.uint64(int(terms.sum()) & 0xFFFFFFFF)))


def tok_records_ok(recs, first):
    """Vectorized check of token records [first, first + len(recs)): lap tags and checksums. Returns how many
    leading records are valid."""
    n = len(recs)
    if n == 0:
        return 0
    seq = np.arange(first, first + n, dtype=np.uint64)
    w = [seq & _M, recs["req_id"] & _M, recs["index"].astype(np.uint64), recs["token"].astype(np.uint64),
         recs["flags"].astype(np.uint64)]
    tot = np.zeros(n, dtype=np.uint64)
    for i, x in enumerate(w):
        tot += _fmix32(x ^ np.uint64((i * 0x9E3779B9) & 0xFFFFFFFF))
    ok = (recs["seq"] == seq) & (_fmix32(tot & _M) == recs["check"].astype(np.uint64))
    bad = np.flatnonzero(~ok)
    return int(bad[0]) if len(bad) else n


TOP_K_MAX = 64                  # GCPU_TOP_K_MAX (abi.h): candidates per logits slice; top_p also sees only the 64 best


def pack_top_kp(top_k=0, top_p=1.0):
    """Pack (top_k, top_p) into GcpuReq word 23 (0 = full-vocab sampling, backward compatible)."""
    tk = max(0, min(int(top_k or 0), 65535))
    tp = 1.0 if top_p is None else float(top_p)
    tp_q16 = 0 if tp >= 1.0 else max(1, min(65534, int(round(tp * 65535.0))))
    return (tk & 0xFFFF) | ((tp_q16 & 0xFFFF) << 16)


def header(rtype, req_id, n_tokens, max_new=0, temperature=0.0, seed=0, eos=(), priority=0, park=False,
           deadline_us=0, ckpt=0, top_k=0, top_p=1.0):
    eos = list(eos)[:MAX_EOS]
    h = np.zeros(REQ_CHECK_WORDS, dtype=np.uint32)
    h[0], h[1] = REQ_MAGIC, rtype
    h[2], h[3] = req_id & 0xFFFFFFFF, req_id >> 32
    h[6], h[7] = n_tokens, max_new
    h[8] = np.float32(temperature).view(np.uint32)
    h[9], h[10], h[11] = seed & 0xFFFFFFFF, len(eos), priority
    h[12:12 + len(eos)] = eos
    h[20], h[21] = REQF_PARK if park else 0, int(deadline_us)
    h[22] = int(ckpt)                                    # SUBMIT: prompt-cache checkpoint after this many tokens
    h[23] = np.uint32(pack_top_kp(top_k, top_p))
    return h


def build_record(header_words, tokens, seq):
    """A complete request record (header with lap tag and checksum, then the tokens) as uint32 words."""
    tokens = np.asarray(tokens, dtype=np.uint32)
    rec = np.zeros(REQ_HEADER_WORDS + len(tokens), dtype=np.uint32)
    rec[:REQ_CHECK_WORDS] = header_words
    rec[REQ_HEADER_WORDS:] = tokens
    rec[4], rec[5] = seq & 0xFFFFFFFF, seq >> 32
    rec[REQ_CHECK_WORDS] = check_words(np.concatenate([rec[:REQ_CHECK_WORDS], tokens]))
    return rec


class ClientAPI:
    """Requests, common to every transport. A transport provides geom, _append(header_words, tokens), poll(),
    stats(), stop_engine(), close()."""

    def submit(self, req_id, tokens, max_new, temperature=0.0, seed=0, eos=(), priority=0, park=False, deadline_us=0,
               ckpt=0, top_k=0, top_p=1.0):
        """New request. park=True: keep it (and its KV) when the turn ends, for resume(). ckpt: hybrid prompt cache,
        the length of a prefix other requests will share (e.g. the system + tools prompt): its state is checkpointed,
        and later prompts that start with it skip its prefill."""
        tokens = list(tokens)
        if not 1 <= len(tokens) <= self.geom["max_prompt"]:
            raise ValueError(f"prompt length {len(tokens)} outside [1, {self.geom['max_prompt']}]")
        self._append(header(REQ_SUBMIT, req_id, len(tokens), max_new, temperature, seed, eos, priority, park,
                            deadline_us, ckpt, top_k=top_k, top_p=top_p), tokens)

    def resume(self, req_id, tokens, max_new, temperature=0.0, seed=0, eos=(), priority=0, park=True, deadline_us=0,
               top_k=0, top_p=1.0):
        """Next turn of a parked request: append tokens (e.g. a tool result) to its context and generate."""
        tokens = list(tokens)
        if len(tokens) > self.geom["max_prompt"]:
            raise ValueError(f"{len(tokens)} tokens > max_prompt {self.geom['max_prompt']}")
        self._append(header(REQ_RESUME, req_id, len(tokens), max_new, temperature, seed, eos, priority, park,
                            deadline_us, top_k=top_k, top_p=top_p), tokens)

    def cancel(self, req_id):
        """End a request in any state (running, waiting or parked) and free its KV. Answered by CANCELLED|FINAL."""
        self._append(header(REQ_CANCEL, req_id, 0), [])

    @staticmethod
    def _stats_dict(stat, heartbeat, state):
        return dict(zip(STATS, (int(x) for x in stat)), heartbeat=int(heartbeat), state=int(state))


class Client(ClientAPI):
    """Local client: the region mapped from /dev/shm. Claims a free lane at open."""

    def __init__(self, name, wait_s=600.0):
        path = "/dev/shm/" + name.lstrip("/")
        t0 = time.time()
        while True:
            try:
                self.fd = os.open(path, os.O_RDWR)
                if os.fstat(self.fd).st_size >= 4096:
                    break
                os.close(self.fd)
            except FileNotFoundError:
                pass
            if time.time() - t0 > wait_s:
                raise TimeoutError(f"no engine at {path}")
            time.sleep(0.05)
        self.mm = mmap.mmap(self.fd, os.fstat(self.fd).st_size)
        self.u32 = np.frombuffer(self.mm, np.uint32)
        self.u64 = np.frombuffer(self.mm, np.uint64)
        while self.get32("magic") != MAGIC or self.get32("state") != STATE_RUNNING:
            if time.time() - t0 > wait_s:
                raise TimeoutError("engine did not reach RUNNING")
            time.sleep(0.05)
        if self.get32("version") != ABI_VERSION:
            raise RuntimeError(f"engine ABI version {self.get32('version')} != client ABI version {ABI_VERSION}")
        g = {k: self.get32(k) for k in GEOM[2:]}
        self._lock = threading.Lock()
        try:
            lane = claim_lane(self.u64, g["nlanes"], fd=self.fd, wait_s=max(1.0, wait_s - (time.time() - t0)),
                              flock=self._flock)
        except BaseException:
            del self.u32, self.u64
            self.mm.close()
            os.close(self.fd)
            raise
        if lane is None:
            raise RuntimeError(f"no free lane (all {g['nlanes']} in use; boot with more --lanes)")
        self.lane = lane
        g["lane"] = lane
        self.geom = g
        self._li, self._lo = (OFF["lane_in"] + 16 * lane) // 8, (OFF["lane_out"] + 16 * lane) // 8
        self.tok = np.frombuffer(self.mm, TOK_DTYPE, count=g["tok_cap"], offset=g["tok_off"] + 32 * g["tok_cap"] * lane)
        self.req_base = g["req_off"] + g["req_cap"] * g["req_rec_bytes"] * lane
        self.req_tail = int(self.u64[self._li])
        self.head = int(self.u64[self._li + 1])

    # -- raw field access --
    def get32(self, k):
        return int(self.u32[OFF[k] // 4])

    def get64(self, k):
        return int(self.u64[OFF[k] // 8])

    def stats(self):
        s = self.u64[OFF["stat"] // 8: OFF["stat"] // 8 + len(STATS)]
        return self._stats_dict(s, self.get64("heartbeat"), self.get32("state"))

    def _flock(self):
        fd = self.fd

        class _L:
            def __enter__(self):
                fcntl.flock(fd, fcntl.LOCK_EX)

            def __exit__(self, *a):
                fcntl.flock(fd, fcntl.LOCK_UN)
        return _L()

    def _append(self, header_words, tokens):
        g = self.geom
        with self._lock:
            tail = self.req_tail
            while tail - int(self.u64[self._lo]) >= g["req_cap"]:            # this lane's ring is full
                time.sleep(0.0005)
            rec = build_record(header_words, tokens, tail)
            off = (self.req_base + (tail % g["req_cap"]) * g["req_rec_bytes"]) // 4
            self.u32[off: off + len(rec)] = rec
            self.req_tail = tail + 1
            self.u64[self._li] = tail + 1                                    # publish (x86 TSO: after the record)

    def poll(self):
        """Return new token records [(req_id, index, token, flags)] and advance this lane's head."""
        tail = int(self.u64[self._lo + 1])
        cap = self.geom["tok_cap"]
        out = []
        while self.head < tail:
            i0 = self.head % cap
            n = min(tail - self.head, cap - i0)
            recs = self.tok[i0: i0 + n].copy()
            if tok_records_ok(recs, self.head) != n:
                raise RuntimeError(f"corrupt token record in lane {self.lane} after {self.head}")
            out += list(zip(recs["req_id"].tolist(), recs["index"].tolist(), recs["token"].tolist(),
                            recs["flags"].tolist()))
            self.head += n
        self.u64[self._li + 1] = self.head
        return out

    def stop_engine(self):
        self.u32[OFF["stop"] // 4] = 1

    def close(self):
        """Give the lane back. The engine cancels whatever this client left running or parked."""
        with self._flock():
            self.u64[self._li + 1] = CLIENT_OFF
            _set_locked(self.u64, self.lane, False)
        del self.tok, self.u32, self.u64            # (closing the file drops the lane's lock)
        self.mm.close()
        os.close(self.fd)


F_OFD_SETLK = getattr(fcntl, "F_OFD_SETLK", 37)   # Linux; Python's fcntl names it from 3.13 on


def _lane_lock(fd, lane, take=True):
    """Lock (or unlock) byte `lane` of the region file with an OFD lock: it belongs to this open file, not to the
    process, so two clients in one process do not share it, and the kernel drops it when the file is closed or the
    process dies. Returns False when another open file holds it."""
    arg = struct.pack("=hh4xqqi4x", fcntl.F_WRLCK if take else fcntl.F_UNLCK, os.SEEK_SET, lane, 1, 0)
    try:
        fcntl.fcntl(fd, F_OFD_SETLK, arg)
        return True
    except OSError as e:
        if e.errno in (errno.EAGAIN, errno.EACCES):
            return False
        raise


def _set_locked(u64, lane, on):
    k = OFF["lane_locked"] // 8
    m = int(u64[k])
    u64[k] = np.uint64((m | 1 << lane) if on else (m & ~(1 << lane) & 0xFFFFFFFFFFFFFFFF))


def claim_lane(u64, nlanes, fd=None, wait_s=10.0, flock=None):
    """Claim a free lane: one whose token head is OFF and whose request ring is drained. The new owner's token head
    starts at the lane's current tail. Returns the lane or None.

    Before taking the lane, wait for two engine iterations: the engine cancels the requests a client left behind in
    the first iteration that sees its lane free, and that iteration must run before the lane has a new owner whose ids
    could meet them (or whose token head could fall before their CANCELLED records).

    flock: a context manager for the region's flock. It is held to choose the lane and to take it, not during the
    wait (a client stopped mid-connect must not block every other connect and close). Without it the caller holds
    the flock throughout.

    With fd (the region file, opened by this client alone: it must hold no lane yet): first free the lanes of clients
    that died (their bit in lane_locked is set but nobody holds their lock) and clear stale bits of free lanes; reserve
    the chosen lane with its lock (other clients skip it) and keep the lock for as long as this file is open."""
    import contextlib
    held = flock or contextlib.nullcontext
    hb = OFF["heartbeat"] // 8

    def at(c):
        return (OFF["lane_in"] + 16 * c) // 8, (OFF["lane_out"] + 16 * c) // 8

    def free(c):
        li, lo = at(c)
        return int(u64[li + 1]) == CLIENT_OFF and int(u64[li]) == int(u64[lo])
    deadline = time.time() + wait_s
    while True:
        with held():
            if fd is not None:
                locked = int(u64[OFF["lane_locked"] // 8])
                for c in range(nlanes):
                    if not locked >> c & 1:
                        continue
                    li, _ = at(c)
                    if int(u64[li + 1]) == CLIENT_OFF:          # stale: its client died while closing or claiming
                        _set_locked(u64, c, False)
                    elif _lane_lock(fd, c):
                        u64[li + 1] = CLIENT_OFF                # its client died: the engine cancels its requests
                        _set_locked(u64, c, False)
                        _lane_lock(fd, c, False)
            lane = next((c for c in range(nlanes) if free(c) and (fd is None or _lane_lock(fd, c))), None)
            if lane is None:
                return None
            h0 = int(u64[hb])
        while int(u64[hb]) < h0 + 2:
            if time.time() > deadline:
                if fd is not None:
                    _lane_lock(fd, lane, False)
                raise TimeoutError("engine loop is not running (heartbeat stopped)")
            time.sleep(0.0002)
        with held():
            if free(lane):                                      # (a claimer that does not lock may have taken it)
                li, lo = at(lane)
                if fd is not None:
                    _set_locked(u64, lane, True)                # before tok_head: a death in between leaves a stale
                u64[li + 1] = u64[lo + 1]                       # bit on a free lane, which the next claim clears
                return lane
        if fd is not None:
            _lane_lock(fd, lane, False)


def run_requests(client, reqs, poll_s=0.0005, timeout_s=600.0, resume=False):
    """Submit reqs [(req_id, tokens, max_new, kwargs)] (or resume them, resume=True) and wait until every one has
    a FINAL record of this turn. Returns {req_id: {"tokens": [...], "flags": last_flags, "t_submit", "t_first",
    "t_done"}}."""
    res = {}
    for rid, toks, mx, kw in reqs:
        res[rid] = {"tokens": [], "flags": 0, "t_submit": time.perf_counter(), "t_first": None, "t_done": None}
        (client.resume if resume else client.submit)(rid, toks, mx, **kw)
    pending = set(res)
    t0 = time.perf_counter()
    while pending:
        recs = client.poll()
        now = time.perf_counter()
        for rid, idx, tok, fl in recs:
            if rid not in res:
                continue
            r = res[rid]
            if not fl & (TOK_CANCELLED | TOK_REJECTED):
                if idx != len(r["tokens"]):
                    raise RuntimeError(f"req {rid}: token index {idx} out of order (have {len(r['tokens'])})")
                r["tokens"].append(tok)
                r["t_first"] = r["t_first"] or now
            if fl & TOK_FINAL:
                r["flags"], r["t_done"] = fl, now
                pending.discard(rid)
        if not recs:
            if now - t0 > timeout_s:
                raise TimeoutError(f"{len(pending)} requests unfinished")
            time.sleep(poll_s)
    return res
