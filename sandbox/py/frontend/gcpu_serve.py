"""gcpu_serve: one command that boots GCPU on a GPU and serves it over HTTP (127.0.0.1 unless --host).

  1. boot the engine with agentd (python -m gcpu_core.boot ... --agentd N), or --attach to a running one;
  2. SIGSTOP the boot process (from here on the engine and agentd run on the GPU alone) and start the host jail
     worker (the only host code in the agent loop: it runs the calls that need a real process);
  3. serve:
       GET  /v1/models
       POST /v1/chat/completions                 OpenAI-compatible, streaming or not, tools (own engine lane)
       POST /v1/agent/tasks                      {prompt, repo, ref?, profile?, max_new?, skills?} -> {id}
       GET  /v1/agent/tasks/{id}                 status, turns, calls by placement, final answer
       GET  /v1/agent/tasks/{id}/events          SSE: TURN / CALL / RESULT / FINAL / ERROR / STATS
       GET  /v1/agent/tasks/{id}/diff            workspace export as a git diff (?format=json, ?binary=1)
       POST /v1/agent/tasks/{id}/cancel          best effort (see agent_api.AgentService.cancel)
       DELETE /v1/agent/tasks/{id}               forget an ended task, remove its clone
       GET  /v1/gcpu/stats                       engine + agentd counters, host CPU of boot / server / jail worker

usage:
  gcpu_serve.py --model FP8_VIEW --gpu 0 --port 8811 --agents 8
  gcpu_serve.py --attach gcpu_fe_dev --model FP8_VIEW --port 8811        # engine booted earlier with that --shm
  gcpu_serve.py --boot-only --model FP8_VIEW --gpu 0 --shm gcpu_fe_dev   # boot, print READY, leave it running
Stop with SIGINT/SIGTERM: the server stops agentd, the jail worker and the engine it booted, and removes its
/dev/shm regions (an attached engine is resumed (SIGCONT) and left running).
"""
import argparse
import asyncio
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SBX_PY = os.path.dirname(HERE)
SBX = os.path.dirname(SBX_PY)
CORE = os.path.join(os.path.dirname(SBX), "core")
for _p in (HERE, SBX_PY, CORE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import model_tok  # noqa: E402


def log(**kw):
    print(json.dumps(dict(kw, t=round(time.time(), 3))), flush=True)


def cpu_s(pid, children=False):
    """utime + stime (all threads) of a process in seconds (children=True: of its waited-for children: git, the
    bwrap jails); None if it is gone."""
    try:
        f = open("/proc/%d/stat" % pid).read().rsplit(")", 1)[1].split()
        k = 13 if children else 11
        return (int(f[k]) + int(f[k + 1])) / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError, TypeError):      # TypeError: no pid (the boot failed)
        return None


def proc_state(pid):
    try:
        return open("/proc/%d/stat" % pid).read().rsplit(")", 1)[1].split()[0]
    except (OSError, TypeError):
        return None


def _pdeathsig(sig):
    def f():
        import ctypes
        ctypes.CDLL("libc.so.6").prctl(1, sig)       # PR_SET_PDEATHSIG: do not outlive the server
    return f


def default_buckets(concurrency, cap=64):
    """1, 2, 4, ... up to the first power of two that holds `concurrency` decode rows (at most cap)."""
    out, b = [], 1
    while True:
        out.append(b)
        if b >= min(concurrency, cap):
            return ",".join(map(str, out))
        b *= 2


def boot_args(a):
    adapter = a.adapter
    if adapter == "auto":
        adapter = model_tok.adapter_for(a.model)
    mtp = a.spec_mtp if a.spec_mtp is not None else 3 if "qwen4" in model_tok.model_type(a.model) else 0
    spec = ["--spec-mtp", str(mtp)] if (adapter == "vllm32" and mtp > 0) else []
    return ["--adapter", adapter, "--dtype", "bfloat16", "--slots", str(a.agents + a.api_slots + a.api_parked),
            "--max-model-len", str(a.max_model_len), "--decode-buckets", a.decode_buckets, "--gpu-mem", str(a.gpu_mem),
            "--agentd", str(a.agents)] + spec + (["--agentd-gpu-only"] if a.gpu_only else []) + \
        (["--agentd-tok", a.agent_tok] if a.agents and a.agent_tok else []) + \
        (["--agentd-python", a.python] if a.python else []) + (["--agentd-py-cubin", a.py_cubin] if a.py_cubin else []) + \
        (["--kv-chunk", str(a.kv_chunk)] if a.kv_chunk > 0 else []) + shlex.split(a.boot_extra)


def boot_engine(a, shm, log_dir, keep=False, timeout_s=1800):
    """Start gcpu_core.boot on --gpu; wait for READY. Returns (Popen, ready dict)."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu), GCPU_HOST_GPU=str(a.gpu), PYTHONPATH=CORE)
    if a.agents:
        env.update(python_env(a, keep))
    out_p, err_p = os.path.join(log_dir, "boot.out"), os.path.join(log_dir, "boot.log")
    cmd = [sys.executable, "-m", "gcpu_core.boot", "--model", a.model, "--shm", shm] + boot_args(a)
    log(event="booting", gpu=a.gpu, shm=shm, cmd=" ".join(cmd[1:]), log=err_p)
    p = subprocess.Popen(cmd, env=env, cwd=CORE, stdout=open(out_p, "w"), stderr=open(err_p, "w"),
                         stdin=subprocess.DEVNULL, start_new_session=True,
                         preexec_fn=None if keep else _pdeathsig(signal.SIGKILL))
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        for line in open(out_p):
            if line.startswith("{") and '"READY"' in line:
                return p, json.loads(line)
        if p.poll() is not None:
            raise RuntimeError("boot failed (rc=%s):\n%s" % (p.returncode, open(err_p).read()[-4000:]))
        time.sleep(1)
    p.kill()
    raise RuntimeError("boot timed out")


def native_python():
    """(cubin, /usr tree) of the GPU-native python3: $AGENTD_PYTHON_NATIVE + $AGENTD_NPY_USR, or sandbox/data. None if
    it is not installed."""
    cub = os.environ.get("AGENTD_PYTHON_NATIVE") or os.path.join(model_tok.DATA, "python_sql.cubin")
    usr = os.environ.get("AGENTD_NPY_USR") or os.path.join(model_tok.DATA, "python_usr")
    return (cub, usr) if os.path.isfile(cub) and os.path.isdir(usr) else None


class Mps:
    """A private user-mode MPS daemon for this server. python3 then runs in its own GPU address space with a stack for
    a few SMs (about 2 GiB); inside agentd's context it would reserve 13 to 54 GiB on an A100."""

    def __init__(self, gpu, keep=False):
        self.dir = tempfile.mkdtemp(prefix="gcpu-mps-")
        self.env = dict(CUDA_MPS_PIPE_DIRECTORY=os.path.join(self.dir, "pipe"), CUDA_MPS_LOG_DIRECTORY=os.path.join(self.dir, "log"))
        for d in self.env.values():
            os.mkdir(d)
        self.p = subprocess.Popen(["nvidia-cuda-mps-control", "-f"], env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), **self.env),
                                  stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                  start_new_session=True, preexec_fn=None if keep else _pdeathsig(signal.SIGTERM))
        for _ in range(50):
            if self.p.poll() is None and self._ctl("get_server_list"):
                return
            time.sleep(0.2)
        self.stop()
        raise RuntimeError("nvidia-cuda-mps-control did not start")

    def _ctl(self, cmd):
        try:
            return subprocess.run(["nvidia-cuda-mps-control"], input=cmd + "\n", text=True, env=dict(os.environ, **self.env),
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            return False

    def stop(self):
        if self.p.poll() is None:
            self._ctl("quit")
            try:
                self.p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()
        shutil.rmtree(self.dir, ignore_errors=True)


def python_env(a, keep=False):
    """Environment that gives the agents python3, if it is installed."""
    found = None if a.python else native_python()      # --python: the older emulated interpreter
    if not found:
        return {}
    env = dict(AGENTD_PYTHON_NATIVE=found[0], AGENTD_NPY_USR=found[1])
    if "AGENTD_NPY_MPS" in os.environ or "CUDA_MPS_PIPE_DIRECTORY" in os.environ or "," in str(a.gpu):
        return env                                     # the caller's own setup
    if shutil.which("nvidia-cuda-mps-control"):
        try:
            a.mps = Mps(a.gpu, keep)
            # the daemon sees only this GPU, so its clients call it 0
            env.update(a.mps.env, AGENTD_NPY_MPS="1", CUDA_VISIBLE_DEVICES="0")
        except (OSError, RuntimeError) as ex:
            log(event="warn", msg="no MPS daemon (%s): python3 will need at least 13.5 GiB of free GPU memory" % ex)
    return env


def plan_agents(a):
    """Decide before loading the model whether agents can run. Returns the reason if not (a.agents becomes 0)."""
    a.agent_tok, why = None, None
    if a.attach:                                       # what the running engine was booted with
        try:
            with open("/dev/shm/%s.info.json" % a.attach) as f:
                why = None if json.load(f).get("agentd") else "the attached engine was booted without them"
        except (OSError, ValueError):
            pass
    elif not a.agents:
        why = "it was started with --agents 0"
    if why is None:
        try:
            if a.attach:
                model_tok.check_agents(a.model)
            else:
                a.agent_tok = model_tok.agent_table(a.model, log=lambda m: log(event="tokenizer_tables", msg=m))
        except model_tok.Unsupported as ex:
            why = "the GPU agent runtime does not support this model (%s)" % ex
            log(event="warn", msg="agents are off, serving the chat API only: " + why)
    if why:
        a.agents = 0
    return why


def find_boot_pid(shm):
    key = ("--shm\x00" + shm + "\x00").encode()
    for x in os.listdir("/proc"):
        if x.isdigit():
            try:
                if key in open("/proc/%s/cmdline" % x, "rb").read() and b"gcpu_core.boot" in open("/proc/%s/cmdline" % x, "rb").read():
                    return int(x)
            except OSError:
                pass
    return None


class Runtime:
    """The processes this server owns or attached to, and their shutdown."""

    def __init__(self, a):
        self.a = a
        self.shm = a.attach or a.shm or ("gcpu_fe_%d" % a.port)
        self.agd = self.shm + "-agentd"
        self.owned = not a.attach
        self.boot = None                 # Popen (owned) or None
        self.boot_pid = None
        self.ready = None
        self.jail = None
        self.cpu0 = {}
        self.t_ready = None
        self.lane = None
        self.agents = None
        self.python = True               # can agents run python3?
        self.agents_off = None           # why there are no agents (None: there are)
        self.jail_restarts = 0
        self._down = False
        self.dead = False                # the GPU stopped (a fault ends every kernel on it): see watch()

    def start(self):
        a = self.a
        os.makedirs(a.log_dir, exist_ok=True)
        if self.owned:
            if os.path.exists("/dev/shm/" + self.shm):
                raise SystemExit("/dev/shm/%s exists (an engine with this tag?); use --attach or another --shm" % self.shm)
            self.boot, self.ready = boot_engine(a, self.shm, a.log_dir)
            self.boot_pid = self.boot.pid
            self.python = bool((self.ready.get("agentd") or {}).get("python"))
            if a.agents and not self.python:
                why = "python3 is not installed (docs/QWEN4_SETUP.md)"
                if a.python or native_python():
                    err = [x.strip() for x in open(os.path.join(a.log_dir, "boot.log"), errors="replace") if x.startswith(("npyvm:", "pyvm:"))]
                    why = err[0] if err else "agentd was built without it (make agentd-npy)"
                log(event="warn", msg="agents have no python3: " + why)
            log(event="ready", pid=self.boot_pid, kv_gib=self.ready.get("kv_gib"), kv_blocks=self.ready.get("kv_blocks"),
                gpu_mem_gib=self.ready.get("gpu_mem_gib"), agentd=self.ready.get("agentd"),
                load_s=self.ready.get("load_s"), capture_s=self.ready.get("capture_s"))
        else:
            self.boot_pid = find_boot_pid(self.shm)
            if self.boot_pid is None:
                raise SystemExit("no gcpu_core.boot process with --shm %s" % self.shm)
            try:
                with open("/dev/shm/%s.info.json" % self.shm) as f:
                    self.python = bool((json.load(f).get("agentd") or {}).get("python"))
            except (OSError, ValueError):
                pass
            log(event="attached", pid=self.boot_pid, shm=self.shm)
        if not a.no_freeze:
            os.kill(self.boot_pid, signal.SIGSTOP)     # engine + agentd are GPU-only from here on
            for _ in range(50):
                if proc_state(self.boot_pid) == "T":
                    break
                time.sleep(0.02)
            time.sleep(0.2)
        self.t_ready = time.time()
        self.cpu0["boot"] = cpu_s(self.boot_pid)
        if a.agents and not a.no_jail_worker and not a.gpu_only:     # GPU-only: there is no host jail at all
            self._spawn_jail()
            threading.Thread(target=self._supervise_jail, name="jail-supervisor", daemon=True).start()

    def watch(self, on_dead, limit_s=20.0):
        """The resident loop counts its rounds in shared memory. When the count stands still, a GPU fault has ended the
        kernels (the frozen boot process cannot tell): fail what is open and let main() start over."""
        def run():
            hb = lambda: (self.lane.c.get64("heartbeat"), self.agents.cl.r.g64("heartbeat") if self.agents else 0)  # noqa: E731
            last, since = [None, None], [time.time()] * 2
            while not self._down:
                time.sleep(1)
                try:
                    now = hb()
                except Exception:  # noqa: BLE001 - the region is going away: shutdown
                    return
                for k in range(2 if self.agents else 1):
                    if now[k] != last[k]:
                        last[k], since[k] = now[k], time.time()
                if time.time() - min(since[:2 if self.agents else 1]) > limit_s and not self._down:
                    self.dead = True
                    log(event="gpu_stopped", msg="the GPU stopped responding (a GPU fault ends every kernel on it)")
                    self.lane.fail("the GPU stopped; the server is restarting")
                    if self.agents is not None:
                        self.agents.fail("the GPU stopped; the server is restarting")
                    on_dead()
                    return
        threading.Thread(target=run, name="gpu-watch", daemon=True).start()

    def _spawn_jail(self):
        """The host jail worker (agentd_host.jail_worker via jail_compat), its output in <log-dir>/jail.out."""
        a = self.a
        jlog = os.path.join(a.log_dir, "jail.jsonl")
        out = open(os.path.join(a.log_dir, "jail.out"), "a")
        self.jail = subprocess.Popen([sys.executable, os.path.join(HERE, "jail_compat.py"), self.agd, jlog],
                                     env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), stdin=subprocess.DEVNULL,
                                     stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
                                     preexec_fn=_pdeathsig(signal.SIGTERM))
        out.close()
        log(event="jail_worker", pid=self.jail.pid, log=jlog, out=os.path.join(a.log_dir, "jail.out"))

    def _supervise_jail(self):
        """Restart the jail worker if it dies (e.g. jail.py being edited): agentd's jail requests wait meanwhile; a
        request the dead worker had taken but not answered is answered by the next worker (the ring head only
        advances after the answer)."""
        k = 0
        while not self._down:
            time.sleep(1)
            if self._down or self.jail is None or self.jail.poll() is None:
                continue
            self.jail_restarts += 1
            delay = min(30, 2 * 2 ** k)
            k += 1
            log(event="warn", msg="jail worker exited (rc=%s); restarting in %d s" % (self.jail.returncode, delay))
            time.sleep(delay)
            if not self._down:
                self._spawn_jail()

    def jail_profile(self):
        try:
            for line in reversed(open(os.path.join(self.a.log_dir, "jail.out")).read().splitlines()):
                if '"seccomp"' in line:
                    return json.loads(line)["seccomp"]
        except (OSError, ValueError):
            pass
        return None

    def mark_serving(self):
        """CPU baselines once the HTTP server is up (startup work - imports, tokenizer load - is reported apart)."""
        self.cpu0["server"] = cpu_s(os.getpid())
        self.cpu0["server_children"] = cpu_s(os.getpid(), True)
        if self.jail is not None:
            self.cpu0["jail"] = cpu_s(self.jail.pid)

    def cpu(self):
        d = dict(boot_pid=self.boot_pid, boot_state=proc_state(self.boot_pid),
                 boot_cpu_s_since_ready=_sub(cpu_s(self.boot_pid), self.cpu0.get("boot")),
                 server_pid=os.getpid(), server_cpu_s=_sub(cpu_s(os.getpid()), 0),
                 server_cpu_s_since_serving=_sub(cpu_s(os.getpid()), self.cpu0.get("server")),
                 server_children_cpu_s=_sub(cpu_s(os.getpid(), True), self.cpu0.get("server_children")),
                 uptime_s=round(time.time() - self.t_ready, 1) if self.t_ready else None)
        if self.jail is not None:
            d.update(jail_pid=self.jail.pid, jail_cpu_s=cpu_s(self.jail.pid), jail_children_cpu_s=cpu_s(self.jail.pid, True),
                     jail_alive=self.jail.poll() is None, jail_restarts=self.jail_restarts, jail_seccomp=self.jail_profile())
        return d

    def shutdown(self):
        if self._down:
            return
        self._down = True
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        a = self.a
        log(event="shutdown", owned=self.owned, cpu=self.cpu())
        if self.agents is not None:
            try:
                if self.owned:
                    self.agents.cl.r.stop()             # agentd's kernel ends; the jail worker sees state != running
            except Exception as ex:  # noqa: BLE001
                log(event="warn", msg="agentd stop: %r" % ex)
            self.agents.close(remove_dirs=not a.keep_work)
        if self.jail is not None:
            _terminate(self.jail.pid, self.jail)
        if self.dead and self.owned and self.boot is not None:
            self.boot.kill()                            # its kernels are gone: nothing would answer a clean stop
        if self.boot_pid:
            try:
                os.kill(self.boot_pid, signal.SIGCONT)
            except ProcessLookupError:
                pass
        if self.lane is not None:
            try:
                self.lane.close(stop_engine=self.owned)
            except Exception as ex:  # noqa: BLE001
                log(event="warn", msg="lane close: %r" % ex)
        elif self.owned and self.boot_pid:
            try:
                from gcpu_core import abi
                c = abi.Client(self.shm, wait_s=5)
                c.stop_engine()
                c.close()
            except Exception as ex:  # noqa: BLE001
                log(event="warn", msg="engine stop: %r" % ex)
        if self.owned and self.boot is not None:
            try:
                self.boot.wait(timeout=90)
            except subprocess.TimeoutExpired:
                log(event="warn", msg="boot process did not exit; SIGKILL %d" % self.boot.pid)
                self.boot.kill()
                self.boot.wait(timeout=30)
            for n in (self.shm, self.agd):
                try:
                    os.unlink("/dev/shm/" + n)
                except FileNotFoundError:
                    pass
            try:
                os.unlink("/tmp/agentd-%s-egress.sock" % self.agd)
            except OSError:
                pass
        if a.mps is not None:
            a.mps.stop()
        log(event="stopped")


def _sub(x, y):
    return None if x is None or y is None else round(x - y, 3)


def _terminate(pid, popen=None, wait_s=10):
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    t0 = time.time()
    while time.time() - t0 < wait_s:
        if popen is not None and popen.poll() is not None:
            return
        time.sleep(0.1)
    try:
        os.kill(pid, signal.SIGKILL)
        if popen is not None:
            popen.wait(timeout=5)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        pass


# engine stats that are levels, not running totals; *_ns totals are exported in seconds
PROM_GAUGES = {"kv_free_blocks": "KV blocks free", "kv_cached_blocks": "KV blocks cached that no request holds",
               "active": "requests in the engine", "parked": "agents parked with their KV", "waiting": "requests waiting for KV"}
PROM_TIMES = {"sched_busy_ns": "scheduler kernel time in steps", "step_ns": "model step time (scheduler end to sampling)",
              "sample_ns": "sampling time", "draft_ns": "draft replay time"}
PROM_CPU = {"boot_cpu_s_since_ready": ("gcpu_host_boot_cpu_seconds_since_ready", "CPU time of the engine's boot process since READY (0: frozen)"),
            "server_cpu_s": ("gcpu_host_server_cpu_seconds", "CPU time of this API server process"),
            "server_children_cpu_s": ("gcpu_host_server_children_cpu_seconds", "CPU time of the server's finished children"),
            "jail_cpu_s": ("gcpu_host_jail_cpu_seconds", "CPU time of the host jail worker"),
            "uptime_s": ("gcpu_uptime_seconds", "seconds since the engine was ready")}
PROM_SKIP = ("pos_", "ph_", "verify_cap", "verify_room", "verify_nodraft", "sched_gpu_ns", "tp_wait_ns")


def prometheus(chat, agents, rt):
    out = []

    def metric(name, kind, help_, value, labels=""):
        out.append("# HELP %s %s\n# TYPE %s %s\n%s%s %s" % (name, help_, name, kind, name, labels, value))
    c = getattr(chat.lane, "c", None)
    if c is not None:
        st = c.stats()
        for k, v in st.items():
            if not isinstance(v, (int, float)) or isinstance(v, bool) or k.startswith(PROM_SKIP):
                continue
            if k in PROM_GAUGES:
                metric("gcpu_engine_" + k, "gauge", PROM_GAUGES[k], v)
            elif k in PROM_TIMES:
                metric("gcpu_engine_" + k[:-3] + "_seconds_total", "counter", PROM_TIMES[k], "%.6f" % (v / 1e9))
            elif not k.endswith("_ns") and k not in ("heartbeat", "state"):
                metric("gcpu_engine_" + k + "_total", "counter", "engine counter " + k, v)
        g = c.geom
        for k in ("nblocks", "nslots", "block_size", "max_model_len"):
            if k in g:
                metric("gcpu_engine_" + k, "gauge", "engine configuration: " + k, g[k])
    a = dict(chat.stats, **(chat.conv.stats if chat.conv else {}))
    for k, v in a.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            metric("gcpu_api_" + k + "_total", "counter", "chat API: " + k, v)
    metric("gcpu_api_active_requests", "gauge", "chat API requests in progress", chat.lane.active())
    if agents is not None:
        metric("gcpu_agent_tasks", "gauge", "agent tasks known to the server", len(agents.tasks))
    cpu = rt.cpu() if callable(getattr(rt, "cpu", None)) else None
    for k, (name, help_) in PROM_CPU.items():
        v = cpu.get(k) if isinstance(cpu, dict) else None
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            metric(name, "gauge", help_, v)
    return "\n".join(out) + "\n"


def create_app(rt, chat, agents, model_name, auth=None):
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
    from openai_api import BadRequest
    from agent_api import TaskError
    from auth import AuthRegistry

    auth = auth or AuthRegistry(None)
    app = FastAPI(title="GCPU", docs_url=None, redoc_url=None, openapi_url=None)

    def err(code, msg, etype="invalid_request_error"):
        return JSONResponse({"error": {"message": msg, "type": etype, "code": code}}, status_code=code)

    def no_agents():
        return err(501, "agents are not available on this server: " + rt.agents_off, "agents_unavailable")

    def who(req: Request):
        return auth.authenticate(req.headers.get("authorization"), req.headers.get("x-api-key"))

    @app.get("/v1/models")
    async def models(request: Request):
        if who(request) is None:
            return err(401, "missing or invalid API key", "authentication_error")
        return {"object": "list", "data": [{"id": model_name, "object": "model", "created": int(rt.t_ready or 0),
                                            "owned_by": "gcpu", "max_model_len": rt.a.max_model_len}]}

    @app.get("/health")
    async def health():
        if rt.dead:
            return JSONResponse({"ok": False, "error": "the GPU stopped; the server is restarting"}, status_code=503)
        return {"ok": True, "auth_enabled": auth.enabled, "agents": agents is not None,
                "python": bool(agents is not None and rt.python)}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        return await generate(request, chat.prepare, chat.stream, chat.complete)

    @app.post("/v1/completions")
    async def completions(request: Request):
        return await generate(request, chat.prepare_completion, chat.stream_text, chat.complete_text)

    async def generate(request, prepare, stream, complete):
        if who(request) is None:
            return err(401, "missing or invalid API key", "authentication_error")
        loop = asyncio.get_running_loop()
        try:
            body = await request.json()
        except ValueError:
            return err(400, "body is not JSON")
        scope = who(request)                          # a parked conversation is only resumed for its own tenant
        try:
            p = await loop.run_in_executor(None, prepare, body, scope)
        except BadRequest as ex:
            return err(ex.code, str(ex))
        p["scope"] = scope
        if p["stream"]:
            async def gen():
                try:
                    async for s in stream(p, loop):
                        yield s
                except BadRequest as ex:
                    yield "data: " + json.dumps({"error": {"message": str(ex), "type": "invalid_request_error"}}) + "\n\n"
            return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})
        job = asyncio.ensure_future(complete(p, loop))

        async def gone():
            while (await request.receive())["type"] != "http.disconnect":
                pass
        watch = asyncio.ensure_future(gone())
        try:
            await asyncio.wait({job, watch}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            watch.cancel()
            if not job.done():                     # the client went away: cancel the engine request
                job.cancel()
        try:
            return await job
        except asyncio.CancelledError:
            return err(499, "the client closed the request")
        except BadRequest as ex:
            return err(ex.code, str(ex))

    @app.post("/v1/agent/tasks")
    async def create_task(request: Request):
        p = who(request)
        if p is None:
            return err(401, "missing or invalid API key", "authentication_error")
        if agents is None:
            return no_agents()
        loop = asyncio.get_running_loop()
        try:
            body = await request.json()
        except ValueError:
            return err(400, "body is not JSON")
        if not isinstance(body, dict):
            return err(400, "body must be an object")
        req_prof = body.get("profile") or agents.default_profile
        if req_prof not in p.profiles:
            return err(403, f"profile {req_prof!r} is not permitted for tenant {p.tenant!r}", "permission_error")
        active_own = sum(1 for x in agents.live() if x.owner == p.tenant)
        if active_own >= p.max_tasks:
            return err(429, f"tenant task quota exceeded ({p.max_tasks})", "rate_limit_error")
        body = dict(body, _tenant=p.tenant, _max_tasks=p.max_tasks)
        try:
            t = await loop.run_in_executor(None, agents.create, body)
        except TaskError as ex:
            return err(ex.code, str(ex), "rate_limit_error" if ex.code == 429 else "invalid_request_error")
        except (ValueError, TypeError, OverflowError) as ex:
            return err(400, str(ex))
        return JSONResponse(t.summary(full=False) | {"skipped_files": [dict(path=p, reason=r) for p, r in t.skipped[:200]]},
                            status_code=201)

    @app.get("/v1/agent/tasks")
    async def list_tasks(request: Request):
        p = who(request)
        if p is None:
            return err(401, "missing or invalid API key", "authentication_error")
        return {"data": [t.summary(full=False) for t in (agents.tasks.values() if agents else ()) if auth.check_owner(p, t.owner)]}

    def get_task(tid, principal):
        try:
            t = agents.tasks.get(int(tid)) if agents else None
        except ValueError:
            return None
        if t is None or not auth.check_owner(principal, t.owner):
            return None
        return t

    @app.get("/v1/agent/tasks/{tid}")
    async def task(tid: str, request: Request):
        p = who(request)
        if p is None:
            return err(401, "missing or invalid API key", "authentication_error")
        t = get_task(tid, p)
        return t.summary() if t else err(404, "no such task")

    @app.get("/v1/agent/tasks/{tid}/events")
    async def task_events(tid: str, request: Request, start: int = 0):
        p = who(request)
        if p is None:
            return err(401, "missing or invalid API key", "authentication_error")
        t = get_task(tid, p)
        if t is None:
            return err(404, "no such task")
        lei = request.headers.get("last-event-id")
        i = int(lei) + 1 if lei and lei.isdigit() else start
        loop = asyncio.get_running_loop()

        async def gen():
            nonlocal i
            while True:
                ev = asyncio.Event()
                t.waiters.append((loop, ev))
                while i < len(t.events):
                    e = t.events[i]
                    yield "id: %d\nevent: %s\ndata: %s\n\n" % (i, e["kind"], json.dumps(e, ensure_ascii=False))
                    i += 1
                if t.terminal():
                    yield "event: done\ndata: %s\n\n" % json.dumps(t.summary(full=False), ensure_ascii=False)
                    return
                try:
                    await asyncio.wait_for(ev.wait(), 15)
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    @app.get("/v1/agent/tasks/{tid}/diff")
    async def task_diff(tid: str, request: Request, format: str = "text", binary: int = 0):
        p = who(request)
        if p is None:
            return err(401, "missing or invalid API key", "authentication_error")
        t = get_task(tid, p)
        if t is None:
            return err(404, "no such task")
        loop = asyncio.get_running_loop()
        try:
            d = await loop.run_in_executor(None, agents.diff, t, bool(binary))
        except TaskError as ex:
            return err(ex.code, str(ex))
        if format == "json":
            return d
        return PlainTextResponse(d["diff"], media_type="text/x-diff")

    @app.post("/v1/agent/tasks/{tid}/cancel")
    async def task_cancel(tid: str, request: Request):
        p = who(request)
        if p is None:
            return err(401, "missing or invalid API key", "authentication_error")
        t = get_task(tid, p)
        if t is None:
            return err(404, "no such task")
        ok = agents.cancel(t)
        return {"id": str(t.id), "cancel_sent": ok, "status": t.status}

    @app.delete("/v1/agent/tasks/{tid}")
    async def task_delete(tid: str, request: Request):
        p = who(request)
        if p is None:
            return err(401, "missing or invalid API key", "authentication_error")
        t = get_task(tid, p)
        if t is None:
            return err(404, "no such task")
        try:
            agents.delete(t)
        except TaskError as ex:
            return err(ex.code, str(ex))
        return {"id": str(t.id), "deleted": True}

    @app.get("/metrics")
    async def metrics(request: Request):
        """Prometheus text format: the engine's counters (shared memory, no GPU work) and the API's."""
        if who(request) is None:
            return err(401, "missing or invalid API key", "authentication_error")
        return PlainTextResponse(prometheus(chat, agents, rt), media_type="text/plain; version=0.0.4")

    @app.get("/v1/gcpu/stats")
    async def gstats(request: Request):
        if who(request) is None:
            return err(401, "missing or invalid API key", "authentication_error")
        return dict(cpu=rt.cpu(), engine=chat.lane.c.stats(), agentd=agents.cl.r.stats() if agents else None,
                    agents_off=rt.agents_off, api=dict(chat.stats, **(chat.conv.stats if chat.conv else {})),
                    api_active=chat.lane.active(),
                    tasks=len(agents.tasks) if agents else 0)

    return app


def sampling_defaults(model, mode):
    """ChatService defaults for requests that set no temperature / top_k / top_p: greedy, or (mode "model") the model's
    generation_config.json, which vllm serve applies by default (Qwen: temperature 1.0, top-k 20, top-p 0.95)."""
    if mode != "model":
        return {}
    try:
        with open(os.path.join(model, "generation_config.json")) as f:
            gc = json.load(f)
    except (OSError, ValueError):
        return {}
    if gc.get("do_sample") is False:
        return {}
    out = {}
    if gc.get("temperature") is not None:
        out["default_temperature"] = float(gc["temperature"])
    if gc.get("top_k") is not None and int(gc["top_k"]) > 0:
        out["default_top_k"] = int(gc["top_k"])
    if gc.get("top_p") is not None:
        out["default_top_p"] = float(gc["top_p"])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="model directory: a Qwen4 FP8 view or a standard Hugging Face model. "
                    "Agents need the Qwen3.5/Qwen4 tokens and tool-call format; other models serve the chat API only")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--port", type=int, default=8811)
    ap.add_argument("--host", default="127.0.0.1",
                    help="address to listen on (0.0.0.0: every interface; needs --api-keys, and the console stays off)")
    ap.add_argument("--trust-remote-code", action="store_true",
                    help="run Python code shipped with the model (its tokenizer); on by itself only for Qwen4's encoder")
    ap.add_argument("--allow-no-auth", action="store_true",
                    help="with a --host other than this machine: serve without --api-keys anyway")
    ap.add_argument("--agents", type=int, default=8, help="agentd agent slots (0: chat API only)")
    ap.add_argument("--api-slots", type=int, default=None,
                    help="concurrent OpenAI API requests, engine slots on top of --agents (default: 4 next to GPU agents, "
                         "32 for a chat-only server)")
    ap.add_argument("--stream-interval-ms", type=float, default=0.0,
                    help="send a stream's tokens at most every N ms (its first and last at once): fewer, larger chunks "
                         "and less host CPU per token; 0 (default): every engine step's tokens as they arrive")
    ap.add_argument("--api-parked", type=int, default=None,
                    help="engine slots that keep finished chat conversations (prompt + answer) for their next turn, "
                         "which then sends only its new tokens (default: --api-slots; 0: off)")
    ap.add_argument("--max-model-len", type=int, default=None,
                    help="context length (default: 32768, or less if the model is made for less)")
    ap.add_argument("--decode-buckets", default=None,
                    help="decode batch sizes with a graph each (default: 1, 2, 4, ... up to agents + API slots, at most 64)")
    ap.add_argument("--gpu-mem", type=float, default=0.80)
    ap.add_argument("--kv-chunk", type=int, default=0, metavar="TOKENS",
                    help="KV for each request this many tokens at a time, not its whole max_tokens at once: many more "
                         "requests fit; a running request may wait (and continue) when the pool is short. 0: off")
    ap.add_argument("--adapter", default="auto", choices=["auto", "vllm", "vllm32"],
                    help="engine adapter: auto (vllm32 for every model with vLLM >= 0.32; on older vLLM vllm32 for "
                         "Qwen3.5/Qwen4 and vllm for the others)")
    ap.add_argument("--api-keys", default=os.environ.get("GCPU_API_KEYS"),
                    help="enable Bearer API key auth & per-tenant isolation ('tenant:key,...' or JSON file)")
    ap.add_argument("--spec-mtp", type=int, default=None, help="MTP speculation depth (default: 3 for Qwen4, else 0)")
    ap.add_argument("--boot-extra", default="", help="more gcpu_core.boot arguments")
    ap.add_argument("--shm", default=None, help="engine region name (default gcpu_fe_<port>); agentd: <shm>-agentd")
    ap.add_argument("--attach", default=None, metavar="SHM", help="use an engine already booted with --shm SHM")
    ap.add_argument("--boot-only", action="store_true", help="boot, print READY, exit (engine keeps running)")
    ap.add_argument("--no-freeze", action="store_true", help="do not SIGSTOP the boot process")
    ap.add_argument("--no-jail-worker", action="store_true", help="another process serves agentd's jail ring")
    ap.add_argument("--python", default=os.environ.get("GCPU_PYTHON"), metavar="SNAP",
                    help="python3 in the RISC-V emulator: the zygote snapshot (vm/README.md). Default: the GPU-native python3 "
                         "($AGENTD_PYTHON_NATIVE + $AGENTD_NPY_USR, or sandbox/data/python_sql.cubin + python_usr/) if installed")
    ap.add_argument("--py-cubin", default=os.environ.get("GCPU_PY_CUBIN"), help="its JIT-compiled kernel (optional)")
    ap.add_argument("--gpu-only", action="store_true", default=True,
                    help="GPU-only system (now the default): boot agentd with --agentd-gpu-only, start no host jail worker, "
                         "default profile gpu-only. Pass --allow-host-jail to opt into host jail escalation.")
    ap.add_argument("--allow-host-jail", action="store_true",
                    help="Opt into the bubblewrap host jail worker for non-GPU commands (disables default --gpu-only mode)")
    ap.add_argument("--served-model-name", default=None)
    ap.add_argument("--thinking", action="store_true", help="API default: the model reasons (<think>) before answering")
    ap.add_argument("--default-max-tokens", type=int, default=8192)
    ap.add_argument("--sampling-defaults", choices=["greedy", "model"], default="greedy",
                    help="for chat requests that set no temperature / top_k / top_p: greedy, or the model's "
                         "generation_config.json (as vllm serve does by default)")
    ap.add_argument("--profile", default="gpu-only", help="default agent policy profile (gpu-only/offline/default)")
    ap.add_argument("--agent-max-new", type=int, default=4096, help="default per-turn token limit of agent tasks")
    ap.add_argument("--encoder", default="official", choices=["official", "compat"],
                    help="prompt encoder: the model's Qwen4 encoder (anti-injection; trust_remote_code from --model) or the "
                         "tokenizer-compat Jinja template")
    ap.add_argument("--log-dir", default=None)
    ap.add_argument("--work-dir", default=None, help="where task clones live (removed at exit unless --keep-work)")
    ap.add_argument("--keep-work", action="store_true")
    ap.add_argument("--keep-tasks", type=int, default=512,
                    help="finished agent tasks kept (their events, diff, clone); older ones are forgotten")
    ap.add_argument("--keep-tasks-hours", type=float, default=24.0, help="... and none longer than this after they end")
    a = ap.parse_args(argv)
    a.mps = None
    a.local_only = a.host in ("127.0.0.1", "localhost", "::1")
    if a.max_model_len is None:
        a.max_model_len = model_tok.default_max_model_len(a.model)
    if not a.local_only and not a.api_keys and not a.allow_no_auth:
        ap.error("--host %s makes the API reachable from other machines: set --api-keys (or --allow-no-auth)" % a.host)
    if a.allow_host_jail:
        a.gpu_only = False
        if a.profile == "gpu-only":
            a.profile = "offline"
    elif a.gpu_only and a.profile == "offline":
        a.profile = "gpu-only"
    tag = a.attach or a.shm or ("gcpu_fe_%d" % a.port)
    a.log_dir = a.log_dir or os.path.join(tempfile.gettempdir(), "gcpu_serve-" + tag)
    a.work_dir = a.work_dir or os.path.join(a.log_dir, "work")

    agents_off = plan_agents(a)
    if a.adapter == "vllm" and model_tok.adapter_for_type("") == "vllm32":
        log(event="warn", msg="--adapter vllm with vLLM >= 0.32: it decodes garbage with vLLM's default attention kernels "
                              "on a B300 (VLLM_BATCH_INVARIANT=1 avoids it); the default vllm32 adapter has no such issue")
    if a.api_slots is None:                            # a chat-only server serves more API requests at once
        a.api_slots = 4 if a.agents else 32
    if a.api_parked is None:
        a.api_parked = a.api_slots
    if a.decode_buckets is None:
        a.decode_buckets = default_buckets(a.agents + a.api_slots)
    if a.boot_only:
        os.makedirs(a.log_dir, exist_ok=True)
        p, ready = boot_engine(a, tag, a.log_dir, keep=True)
        print(json.dumps(dict(ready, boot_pid=p.pid)), flush=True)
        return

    def _exit(sig, frame):
        raise SystemExit(128 + sig)
    # uvicorn re-raises the signal it caught after a graceful shutdown: make SIGTERM an exception (like SIGINT),
    # so the cleanup below always runs
    signal.signal(signal.SIGTERM, _exit)
    rt = Runtime(a)
    rt.agents_off = agents_off
    server = None
    try:
        rt.start()
        from transformers import AutoTokenizer
        from openai_api import ChatService, EngineLane
        from agent_api import AgentService
        tokdir = model_tok.tokenizer_dir(a.model)
        tok_dec = AutoTokenizer.from_pretrained(tokdir)
        tok_enc = None
        if a.encoder == "official":
            # the model's own chat encoder. For Qwen4, message text is encoded with allow_special=False, so text can never
            # become a control token (the Jinja template in tokenizer-compat has no such protection); same ids otherwise
            # Python shipped with a model runs only for Qwen4 (its encoder is code) or with --trust-remote-code
            trust = a.trust_remote_code or "qwen4" in model_tok.model_type(a.model)
            try:
                tok_enc = AutoTokenizer.from_pretrained(a.model, trust_remote_code=trust)
            except Exception as ex:  # noqa: BLE001
                log(event="warn", msg="the model's own encoder is unavailable (%r); using %s" % (ex, tokdir))
        if tok_enc is None:
            tok_enc = AutoTokenizer.from_pretrained(tokdir)
        log(event="tokenizer", encoder=type(tok_enc).__name__, decoder=type(tok_dec).__name__,
            segment_cache=model_tok.cache_segments(tok_enc))
        enc_lock = threading.Lock()
        rt.lane = EngineLane(rt.shm, interval_s=a.stream_interval_ms / 1000.0)
        if rt.agents_off is None:
            rt.agents = AgentService(rt.agd, tok_enc, enc_lock, rt.lane, a.work_dir, max_new=a.agent_max_new, profile=a.profile,
                                     keep_tasks=a.keep_tasks, keep_s=a.keep_tasks_hours * 3600.0,
                                     python=rt.python)
        name = a.served_model_name or os.path.basename(a.model.rstrip("/"))
        import uvicorn

        async def _serve():
            from auth import AuthRegistry
            auth = AuthRegistry(a.api_keys)
            chat = ChatService(rt.lane, tok_enc, tok_dec, model_tok.ChatTokens(tok_dec, tokdir), enc_lock, name, a.max_model_len, asyncio.Semaphore(a.api_slots),
                               default_thinking=a.thinking, default_max_tokens=a.default_max_tokens, parked=a.api_parked,
                               **sampling_defaults(a.model, a.sampling_defaults))
            app = create_app(rt, chat, rt.agents, name, auth=auth)
            here = "127.0.0.1" if a.local_only or a.host in ("0.0.0.0", "::") else a.host
            url = "http://%s:%d" % ("[%s]" % here if ":" in here else here, a.port)
            try:                                          # the console: GET /console, /console/screen.txt, POST /console/cmd
                if not auth.enabled and a.local_only:     # it shows every tenant's tasks and can approve tool calls
                    sys.path.insert(0, os.path.dirname(HERE))
                    from console.commands import Console
                    from console.observe import Observer
                    from console.web import install
                    install(app, Console(Observer(rt.shm, gpu=str(a.gpu).split(",")[0]), api=url))
                fj = "/dev/shm/%s.frontend.json" % rt.shm
                with open(os.open(fj, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
                    json.dump(dict(url=url, console=None if auth.enabled or not a.local_only else url + "/console",
                                   pid=os.getpid()), f)
            except Exception as ex:  # noqa: BLE001 - the API works without the console
                log(event="warn", msg="console unavailable: %r" % ex)
            nonlocal server
            server = uvicorn.Server(uvicorn.Config(app, host=a.host, port=a.port, log_level="warning",
                                                   timeout_keep_alive=30, timeout_graceful_shutdown=5))
            rt.mark_serving()
            log(event="serving", url=url, host=a.host, model=name, shm=rt.shm, agentd=rt.agd,
                lane=rt.lane.c.lane, agentd_lane=rt.agents.cl.r.g32("lane") if rt.agents else None,
                agents_off=rt.agents_off)
            loop = asyncio.get_running_loop()

            def stop_serving():
                time.sleep(1)                             # the failed requests still get their answers
                loop.call_soon_threadsafe(setattr, server, "should_exit", True)
            rt.watch(stop_serving)
            await server.serve()
        asyncio.run(_serve())
    finally:
        rt.shutdown()
    if rt.dead and rt.owned:
        # start over in place: same arguments, same port. Give up if it keeps happening right after the start
        n = int(os.environ.get("GCPU_RESTARTS", "0")) + 1 if time.time() - rt.t_ready < 300 else 1
        if n > 3:
            raise SystemExit("the GPU stopped %d times in a row right after the start" % (n - 1))
        log(event="restarting", attempt=n)
        os.execve(sys.executable, [sys.executable, os.path.abspath(__file__)] + (argv if argv is not None else sys.argv[1:]),
                  dict(os.environ, GCPU_RESTARTS=str(n)))
    if rt.dead:
        raise SystemExit("the attached engine's GPU stopped")


if __name__ == "__main__":
    main()
