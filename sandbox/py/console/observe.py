"""Read-only observer of a running GCPU system.

Maps the engine region and the agentd region read-only (it never claims a lane and never consumes agentd's event
ring: it follows the ring behind whoever reads it), asks NVML about the GPU, and /proc about the boot process.
Everything the console shows comes from one Observer.sample() per refresh.
"""
import collections
import json
import mmap
import os
import re
import struct
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SBX = os.path.dirname(os.path.dirname(HERE))
ROOT = os.path.dirname(SBX)

CLIENT_OFF = 0xFFFFFFFFFFFFFFFF
EV_KIND = {1: "TURN", 2: "CALL", 3: "RESULT", 4: "FINAL", 5: "ERROR", 6: "STATS", 7: "FILE", 8: "DELETED", 9: "WSDONE",
           10: "ASK", 11: "VERIFY"}
PLACE = {0: "GPU", 1: "JAIL", 2: "NET", 3: "HOSTFS", 4: "DEVICE", 5: "INVALID"}
VERDICT = {0: "ok", 1: "DENY", 2: "ASK"}
CALL_RE = re.compile(r"<function=([\w.-]+)>\s*(?:<parameter=([\w.-]+)>\s*(.*?)\s*</parameter>)?", re.S)
CALL_BLOCK = re.compile(r"<function=.*?(?:</function>|$)", re.S)


PATH_TAG = re.compile(r"<path>.*?</path>|<type>\w*</type>", re.S)
TAGS = re.compile(r"</?(?:content|entries)>")


def short(tid):
    """A task id as the log shows it: front-end ids are long; their last 6 digits are enough (commands accept them)."""
    s = str(tid)
    return s if len(s) <= 8 else s[-6:]


def _ro_map(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        return mmap.mmap(fd, os.fstat(fd).st_size, mmap.MAP_SHARED, mmap.PROT_READ)
    finally:
        os.close(fd)


class Engine:
    """The engine's control page and token rings (read-only)."""

    def __init__(self, shm):
        import sys
        sys.path.insert(0, os.path.join(ROOT, "core"))
        from gcpu_core import abi
        self.abi, self.mm = abi, _ro_map("/dev/shm/" + shm)
        self.geom = {k: struct.unpack_from("<I", self.mm, abi.OFF[k])[0] for k in abi.GEOM}

    def u64(self, off):
        return struct.unpack_from("<Q", self.mm, off)[0]

    def sample(self):
        a, OFF = self.abi, self.abi.OFF
        st = struct.unpack_from("<%dQ" % len(a.STATS), self.mm, OFF["stat"])
        stats = dict(zip(a.STATS, st))
        nl = self.geom["nlanes"]
        tok = sum(self.u64(OFF["lane_out"] + 16 * k + 8) for k in range(nl))
        used = sum(1 for k in range(nl) if self.u64(OFF["lane_in"] + 16 * k + 8) != CLIENT_OFF)
        return dict(stats=stats, tokens=tok, lanes_used=used, heartbeat=self.u64(OFF["heartbeat"]),
                    state=struct.unpack_from("<I", self.mm, OFF["state"])[0],
                    stop=struct.unpack_from("<I", self.mm, OFF["stop"])[0])


class Agentd:
    """agentd's control page, and its event ring followed without consuming it."""
    C32 = dict(magic=0, version=4, max_agents=8, think=12, ntask=16, task_bytes=20, nev=24, ev_bytes=28, njail=32,
               jail_bytes=36, lane=40, state=44, stop=48, nworkers=52)
    C64 = dict(task_tail=64, task_head=72, ev_tail=80, ev_head=88, jq_tail=96, jq_head=104, jr_tail=112, jr_head=120,
               heartbeat=128, stat=136)
    STATS = ["turns", "calls", "gpu", "jail", "net", "denied", "invalid", "tasks_done", "tool_cycles", "encode_cycles",
             "jobs", "want_overwrites", "job_cycles"]

    def __init__(self, name, backlog=512):
        self.mm = _ro_map("/dev/shm/" + name)
        g = lambda k: struct.unpack_from("<I", self.mm, self.C32[k])[0]   # noqa: E731
        self.nev, self.ev_bytes = g("nev"), g("ev_bytes")
        self.max_agents, self.nworkers = g("max_agents"), g("nworkers")
        self.ev_off = 4096 + g("ntask") * g("task_bytes")
        tail = self.g64("ev_tail")
        self.cursor = max(0, tail - min(backlog, self.nev - 1))   # start a little in the past
        self.lost = 0

    def g64(self, k):
        return struct.unpack_from("<Q", self.mm, self.C64[k])[0]

    def g32(self, k):
        return struct.unpack_from("<I", self.mm, self.C32[k])[0]

    def events(self, limit=4096):
        out = []
        tail = self.g64("ev_tail")
        if tail - self.cursor >= self.nev:                       # fell behind: the oldest are overwritten
            self.lost += tail - self.cursor - (self.nev - 1)
            self.cursor = tail - (self.nev - 1)
        while self.cursor < tail and len(out) < limit:
            off = self.ev_off + (self.cursor % self.nev) * self.ev_bytes
            seq, task, kind, turn, call, place, verdict, ex, n, total = struct.unpack_from("<QQIIIIIiII", self.mm, off)
            if seq != self.cursor + 1:                           # overwritten meanwhile, or not written yet
                if seq > self.cursor + 1:
                    self.cursor += 1
                    self.lost += 1
                    continue
                break
            payload = bytes(self.mm[off + 48: off + 48 + min(n, 4096)])
            sub = task if task >> 63 else None
            parent = (task >> 8) & ((1 << 55) - 1) if sub else task
            out.append(dict(task=parent, sub=sub, kind=EV_KIND.get(kind, str(kind)), turn=turn, call=call,
                            place=PLACE.get(place, str(place)), verdict=VERDICT.get(verdict, str(verdict)), exit=ex,
                            total=total, payload=payload))
            self.cursor += 1
        return out

    def sample(self):
        st = struct.unpack_from("<%dQ" % len(self.STATS), self.mm, self.C64["stat"])
        return dict(stats=dict(zip(self.STATS, st)), state=self.g32("state"), heartbeat=self.g64("heartbeat"),
                    queued=self.g64("task_tail") - self.g64("task_head"), jail_queue=self.g64("jq_tail") - self.g64("jq_head"),
                    max_agents=self.max_agents, workers=self.nworkers, lost=self.lost)


class Gpu:
    """NVML (pynvml) when available, else nvidia-smi."""

    def __init__(self, index):
        self.index, self.nv = index, None
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nv, self.h = pynvml, pynvml.nvmlDeviceGetHandleByIndex(int(index))
        except Exception:  # noqa: BLE001
            self.nv = None
        self.static = self._static()

    def _static(self):
        if self.nv:
            n, h = self.nv, self.h
            name = n.nvmlDeviceGetName(h)
            name = name.decode() if isinstance(name, bytes) else name
            try:
                cc = n.nvmlDeviceGetCudaComputeCapability(h)
            except Exception:  # noqa: BLE001
                cc = (0, 0)
            try:
                plim = n.nvmlDeviceGetEnforcedPowerLimit(h) / 1000
            except Exception:  # noqa: BLE001
                plim = 0
            return dict(name=name, cc="sm_%d%d" % cc, power_limit=plim,
                        pci=n.nvmlDeviceGetPciInfo(h).busId.decode() if isinstance(n.nvmlDeviceGetPciInfo(h).busId, bytes)
                        else n.nvmlDeviceGetPciInfo(h).busId)
        try:                                                     # nvidia-smi fallback (no pynvml)
            import subprocess
            q = "name,compute_cap,pci.bus_id,power.limit"
            r = subprocess.run(["nvidia-smi", "-i", str(self.index), "--query-gpu=" + q, "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=5).stdout.strip().split(", ")
            return dict(name=r[0], cc="sm_" + r[1].replace(".", ""), pci=r[2], power_limit=float(r[3]))
        except Exception:  # noqa: BLE001
            return dict(name="GPU %s" % self.index, cc="?", power_limit=0, pci="?")

    def sample(self):
        if self.nv:
            n, h = self.nv, self.h
            m = n.nvmlDeviceGetMemoryInfo(h)
            u = n.nvmlDeviceGetUtilizationRates(h)
            d = dict(mem_used=m.used, mem_total=m.total, util=u.gpu, mem_util=u.memory,
                     temp=n.nvmlDeviceGetTemperature(h, 0), power=n.nvmlDeviceGetPowerUsage(h) / 1000,
                     pstate=n.nvmlDeviceGetPerformanceState(h), sm_clock=n.nvmlDeviceGetClockInfo(h, 1),
                     pcie="Gen%d x%d" % (n.nvmlDeviceGetCurrPcieLinkGeneration(h), n.nvmlDeviceGetCurrPcieLinkWidth(h)))
            return d
        try:
            import subprocess
            q = ("memory.used,memory.total,utilization.gpu,utilization.memory,temperature.gpu,power.draw,pstate,clocks.sm,"
                 "pcie.link.gen.current,pcie.link.width.current")
            r = subprocess.run(["nvidia-smi", "-i", str(self.index), "--query-gpu=" + q, "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=2).stdout.strip().split(", ")
            return dict(mem_used=int(r[0]) << 20, mem_total=int(r[1]) << 20, util=int(r[2]), mem_util=int(r[3]),
                        temp=int(r[4]), power=float(r[5]), pstate=int(r[6].strip("P")), sm_clock=int(r[7]),
                        pcie="Gen%s x%s" % (r[8], r[9]))
        except Exception:  # noqa: BLE001
            return dict(mem_used=0, mem_total=1, util=0, mem_util=0, temp=0, power=0, pstate=0, sm_clock=0, pcie="?")


def proc_info(pid):
    """state letter, CPU seconds, age (s) of a process, or None."""
    try:
        f = open("/proc/%d/stat" % pid).read()
        rest = f[f.rindex(")") + 2:].split()
        hz = os.sysconf("SC_CLK_TCK")
        boot = float(open("/proc/uptime").read().split()[0])
        return dict(state=rest[0], cpu_s=(int(rest[11]) + int(rest[12])) / hz, age_s=boot - int(rest[19]) / hz)
    except Exception:  # noqa: BLE001
        return None


class Task:
    __slots__ = ("id", "turns", "calls", "gpu", "jail", "net", "denied", "status", "last", "t0", "t1", "asks", "files", "exported", "wait")

    def __init__(self, tid, now):
        self.id, self.turns, self.calls, self.gpu, self.jail, self.net, self.denied = tid, 0, 0, 0, 0, 0, 0
        self.status, self.last, self.t0, self.t1, self.asks, self.files = "run", "", now, None, {}, 0
        self.exported = []
        self.wait = None                        # wait: "host" (a jail/network call) or "sub" (a subagent) in flight


class Observer:
    """Everything the console shows, refreshed by sample(); keeps rate histories, the task table and the log."""

    def __init__(self, shm, gpu=None, agentd=None, log_lines=20000):
        self.shm = shm
        self.info = self._json("/dev/shm/%s.info.json" % shm)
        self.front = self._json("/dev/shm/%s.frontend.json" % shm)
        self.engine = Engine(shm)
        an = agentd or (self.info.get("agentd") or {}).get("shm") or shm + "-agentd"
        self.agentd = Agentd(an) if os.path.exists("/dev/shm/" + an) else None
        if gpu is None:
            gpu = str(self.info.get("gpu", "0")).split(",")[0]
        self.gpu = Gpu(gpu)
        self.t_start = time.time()
        self.hist = collections.defaultdict(lambda: collections.deque(maxlen=120))
        self.peak_tps = 0.0
        self.prev = None
        self.log = collections.deque(maxlen=log_lines)           # (t, task, text, kind)
        self.tasks = collections.OrderedDict()
        self.turn_calls = {}                                     # (task, sub, turn) -> [(name, arg)]
        self.chat = collections.deque(maxlen=400)                 # console chat lines
        self.last = {}

    @staticmethod
    def _json(path):
        try:
            return json.load(open(path))
        except Exception:  # noqa: BLE001
            return {}

    def _task(self, tid, now):
        t = self.tasks.get(tid)
        if t is None:
            t = self.tasks[tid] = Task(tid, now)
            while len(self.tasks) > 1000:
                self.tasks.popitem(last=False)
        return t

    def _feed(self, e, now):
        k, tid = e["kind"], e["task"]
        who = "t%s%s" % (short(tid), (".s%d" % (e["sub"] & 0xFF)) if e["sub"] else "")
        t = self._task(tid, now)
        pl = e["payload"].decode("utf-8", "replace")
        if k == "TURN":
            calls = [(m.group(1), (m.group(3) or "").strip().replace("\n", " ")) for m in CALL_RE.finditer(pl)]
            self.turn_calls[(tid, e["sub"], e["turn"])] = calls
            if not e["sub"]:
                t.turns += 1
            text = CALL_BLOCK.sub("", pl).replace("<tool_call>", "").replace("</tool_call>", "")
            text = " ".join(text.split())
            if text:
                self.log.append((now, tid, "%-10s say   %s" % (who, text), "say"))
        elif k == "RESULT":
            calls = self.turn_calls.get((tid, e["sub"], e["turn"]), [])
            name, arg = calls[e["call"]] if e["call"] < len(calls) else ("call", "")
            t.calls += 1
            if e["verdict"] != "ok":
                t.denied += 1
            elif e["place"] == "GPU":
                t.gpu += 1
            elif e["place"] == "NET":
                t.net += 1
            else:
                t.jail += 1
            t.asks.pop((e["sub"] or tid, e["call"]), None)
            t.wait = None
            out = " ".join(TAGS.sub(" ", PATH_TAG.sub("", pl)).split())[:60]   # read: drop <path>/<type>/<content> tags
            mark = e["verdict"] if e["verdict"] != "ok" else ("ok" if e["exit"] == 0 else "x%d" % e["exit"])
            t.last = "%s %s" % (name, arg[:40])
            self.log.append((now, tid, "%-10s #%-2d %-9s %-6s %-4s %s  -> %s" % (who, e["call"], name[:9], e["place"],
                                                                                 mark, arg[:48], out), "call"))
        elif k == "CALL":
            t.wait = "host" if e["exit"] == -1 else "sub"
            self.log.append((now, tid, "%-10s #%-2d %-9s %-6s ....  %s" % (who, e["call"], "->host" if e["exit"] == -1 else
                                                                            "subagent", e["place"], " ".join(pl.split())[:70]), "host"))
        elif k == "ASK":
            reason, _, cmd = pl.partition("\0")
            t.asks[(e["sub"] or tid, e["call"])] = cmd
            t.status = "ask"
            self.log.append((now, tid, "%-10s #%-2d ASK   %-6s approve %d %d | deny %d %d :: %s" % (
                who, e["call"], e["place"], e["sub"] or tid, e["call"], e["sub"] or tid, e["call"], cmd[:60]), "ask"))
        elif k == "FINAL":
            if not e["sub"]:
                text = " ".join(pl.split()[-40:])
                self.log.append((now, tid, "%-10s FINAL %s" % (who, text[-120:]), "final"))
        elif k == "ERROR":
            t.status = "error"
            self.log.append((now, tid, "%-10s ERROR %s" % (who, " ".join(pl.split())[:110]), "error"))
        elif k == "FILE":
            (pn,) = struct.unpack_from("<I", e["payload"], 0)
            size, off = struct.unpack_from("<II", e["payload"], 4 + pn)
            if off == 0:
                t.files += 1
                t.exported.append((e["payload"][4:4 + pn].decode("utf-8", "replace"), size))
        elif k == "DELETED":
            t.exported.append(("-" + pl, 0))
        elif k == "WSDONE":
            f, d, nb, drop = struct.unpack_from("<IIII", e["payload"], 0) if len(e["payload"]) >= 16 else (0, 0, 0, 0)
            shown = [p for p, _ in t.exported if not p.lstrip("-").startswith((".git/", "__pycache__/")) and "/__pycache__/" not in p]
            more = len(t.exported) - len(shown[:5])
            self.log.append((now, tid, "%-10s EXPORT %d files %d deleted %d B%s: %s%s" % (
                who, f, d, nb, (" (%d DROPPED)" % drop) if drop else "", ", ".join(shown[:5]) or "-",
                (" +%d more" % more) if more > 0 else ""), "file"))
            t.exported = []
        elif k == "STATS" and not e["sub"]:
            if t.status != "error":
                t.status = "done"
            t.t1 = now
            st = struct.unpack("<8I", e["payload"][:32]) if len(e["payload"]) >= 32 else (0,) * 8
            self.log.append((now, tid, "%-10s DONE  turns %d calls %d gpu %d jail %d net %d denied %d" % ((who,) + st[:6]), "done"))
        if t.status == "ask" and not t.asks:
            t.status = "run"

    def sample(self, gpu=True):
        """gpu=False: reuse the last GPU reading (the console samples without a viewer only to keep up with events)."""
        now = time.time()
        e = self.engine.sample()
        a = self.agentd.sample() if self.agentd else None
        g = self.gpu.sample() if gpu or not self.last else self.last["gpu"]
        if self.agentd:
            for ev in self.agentd.events():
                self._feed(ev, now)
        cur = dict(t=now, tokens=e["tokens"], stats=e["stats"])
        r = {}
        if self.prev:
            dt = max(1e-3, now - self.prev["t"])
            s0, s1 = self.prev["stats"], e["stats"]
            r["tok_s"] = (e["tokens"] - self.prev["tokens"]) / dt
            r["prefill_s"] = (s1["prefill_tokens"] - s0["prefill_tokens"]) / dt
            ds = s1["decode_steps"] - s0["decode_steps"]
            r["rows_step"] = (s1["decode_rows"] - s0["decode_rows"]) / ds if ds else 0.0
            dd = s1["draft_tokens"] - s0["draft_tokens"]
            r["accept"] = (s1["accepted_tokens"] - s0["accepted_tokens"]) / dd if dd else None
            r["steps_s"] = (s1["iters"] - s0["iters"]) / dt
            r["busy"] = min(100.0, 100.0 * (s1.get("step_ns", 0) - s0.get("step_ns", 0)) / (dt * 1e9))
            self.hist["busy"].append(r["busy"])
            self.peak_tps = max(self.peak_tps, r["tok_s"])
            self.hist["tok_s"].append(r["tok_s"])
        self.hist["util"].append(g["util"])
        self.prev = cur
        boot = proc_info(int(self.info["pid"])) if self.info.get("pid") else None
        self.last = dict(engine=e, agentd=a, gpu=g, gpu_static=self.gpu.static, rates=r, boot=boot, now=now)
        return self.last
