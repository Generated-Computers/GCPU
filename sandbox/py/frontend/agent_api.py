"""Agent API: the whole agent loop runs on the GPU (agentd). The host imports a git repository into the task's
workspace image, submits the task, follows agentd's event stream, and turns the workspace export into a git diff.

Host work (honest accounting): git clone / ls-files / diff, reading the files, tokenizing the prompt, writing the
task slot, reading events, applying the export. Per turn and per tool call there is no host work except the jail
worker, for the calls that need a real process.

Untrusted input: the repository and everything the agent writes. Nothing from the repository is executed: git
runs with no user/system config (no hooks, filters, fsmonitor, textconv or external diff), exported paths are
validated (relative, no '..', nothing under .git) and written without following symlinks.
"""
import os
import shutil
import stat
import struct
import subprocess
import tempfile
import threading
import time
import uuid
import secrets

import agentd_host
import gpu_diff
import tools_spec

GIT_ENV = dict(GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_NOSYSTEM="1", GIT_TERMINAL_PROMPT="0",
               GIT_LFS_SKIP_SMUDGE="1", GIT_ASKPASS="/bin/false", SSH_ASKPASS="/bin/false", LC_ALL="C")
GIT_SAFE = ["-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false", "-c", "diff.external=",
            "-c", "core.symlinks=true", "-c", "protocol.ext.allow=never"]
PROFILES = set(agentd_host.PROFILES)


class TaskError(Exception):
    def __init__(self, msg, code=400):
        super().__init__(msg)
        self.code = code


def git(args, cwd=None, timeout=300, check=True, input=None):
    env = dict(os.environ, **GIT_ENV)
    r = subprocess.run(["git"] + GIT_SAFE + args, cwd=cwd, env=env, timeout=timeout, input=input,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if check and r.returncode != 0:
        raise TaskError("git %s failed: %s" % (args[0], r.stderr.decode("utf-8", "replace")[-800:]))
    return r


def clone(repo, ref, dest):
    """git clone --depth 1 (a local path or a URL) into dest; returns (source, commit)."""
    src = repo
    if os.path.isdir(repo):
        src = "file://" + os.path.abspath(repo)
    elif not (repo.startswith("https://") or repo.startswith("http://") or repo.startswith("git@")
              or repo.startswith("ssh://") or repo.startswith("file://")):
        raise TaskError("repo must be a local directory or a git URL")
    args = ["clone", "--depth", "1", "--no-recurse-submodules", "--quiet"]
    if ref:
        r = git(args + ["--branch", ref, "--", src, dest], check=False)
        if r.returncode != 0:                         # a commit id: fetch it alone, then check it out
            shutil.rmtree(dest, ignore_errors=True)
            os.makedirs(dest)
            git(["init", "--quiet"], cwd=dest)
            git(["fetch", "--depth", "1", "--quiet", "--", src, ref], cwd=dest)
            git(["checkout", "--quiet", "FETCH_HEAD"], cwd=dest)
    else:
        git(args + ["--", src, dest])
    commit = git(["rev-parse", "HEAD"], cwd=dest).stdout.decode().strip()
    return src, commit


def import_files(root, budget, max_file=1 << 20, max_binary=64 << 10, max_files=8000):
    """Tracked files of the clone -> ({path: bytes}, skipped [(path, reason)], image bytes). Never follows links.
    Smallest files first, so that as many files as possible fit the task slot's budget."""
    out = git(["ls-files", "-z", "--cached"], cwd=root).stdout.split(b"\0")
    cand, skipped = [], []
    for pb in out:
        if not pb:
            continue
        p = pb.decode("utf-8", "surrogateescape")
        if p == ".git" or p.startswith(".git/") or "/.git/" in p:
            continue
        try:
            st = os.lstat(os.path.join(root, p))
        except OSError:
            skipped.append((p, "missing"))
            continue
        if stat.S_ISLNK(st.st_mode):
            skipped.append((p, "symlink"))
        elif not stat.S_ISREG(st.st_mode):
            skipped.append((p, "not a regular file (submodule?)"))
        elif st.st_size > max_file:
            skipped.append((p, "larger than %d bytes" % max_file))
        else:
            cand.append((st.st_size, p))
    files, used = {}, 4
    for size, p in sorted(cand):
        cost = 8 + len(("/workspace/" + p).encode("utf-8", "surrogateescape")) + size
        if used + cost > budget or len(files) >= max_files:
            skipped.append((p, "over the workspace budget"))
            continue
        try:
            fd = os.open(os.path.join(root, p), os.O_RDONLY | os.O_NOFOLLOW)
            with os.fdopen(fd, "rb") as f:
                d = f.read(max_file + 1)
        except OSError:
            skipped.append((p, "unreadable"))
            continue
        if b"\0" in d[:8192] and len(d) > max_binary:
            skipped.append((p, "binary larger than %d bytes" % max_binary))
            continue
        files[p] = d
        used += 8 + len(("/workspace/" + p).encode("utf-8", "surrogateescape")) + len(d)
    files = dict(sorted(files.items()))
    return files, skipped, used


def safe_rel(p):
    """An exported path -> a safe relative path, or None (absolute, '..', NUL, or inside .git)."""
    if p.startswith("/workspace/"):
        p = p[len("/workspace/"):]
    if not p or p.startswith("/") or "\0" in p or "\\" in p:
        return None
    parts = p.split("/")
    for c in parts:
        if c in ("", ".", ".."):
            return None
        if c.lower().rstrip(". ") == ".git":
            return None
    return p


def _ensure_parent(root, rel):
    """mkdir -p of rel's parent inside root, refusing to pass through a symlink or a file."""
    cur = root
    for c in rel.split("/")[:-1]:
        cur = os.path.join(cur, c)
        try:
            st = os.lstat(cur)
        except FileNotFoundError:
            os.mkdir(cur)
            continue
        if stat.S_ISLNK(st.st_mode):
            raise TaskError("export path %r passes through a symlink" % rel)
        if not stat.S_ISDIR(st.st_mode):
            os.unlink(cur)                            # a file became a directory
            os.mkdir(cur)


def _is_transient_artifact(rel):
    """Skip generated Python bytecode (__pycache__/*.pyc) from exported diffs so `git apply` always succeeds."""
    parts = rel.split("/")
    if "__pycache__" in parts:
        return True
    return rel.endswith((".pyc", ".pyo"))


def apply_export(root, files, modes, deleted):
    """Write the exported workspace onto the clean clone. Returns warnings."""
    warn = []
    for p in sorted(deleted):
        rel = safe_rel(p)
        if rel is None:
            warn.append("refused deleted path %r" % p)
            continue
        if _is_transient_artifact(rel):
            continue
        full = os.path.join(root, rel)
        try:
            _ensure_parent(root, rel)
            st = os.lstat(full)
            if stat.S_ISDIR(st.st_mode):
                warn.append("deleted path %r is a directory in the clone" % rel)
            else:
                os.unlink(full)
        except FileNotFoundError:
            pass
        except TaskError as ex:
            warn.append(str(ex))
    for p, data in sorted(files.items()):
        rel = safe_rel(p)
        if rel is None:
            warn.append("refused exported path %r" % p)
            continue
        if _is_transient_artifact(rel):
            continue
        full = os.path.join(root, rel)
        try:
            _ensure_parent(root, rel)
        except TaskError as ex:
            warn.append(str(ex))
            continue
        mode = None
        try:
            st = os.lstat(full)
            if stat.S_ISDIR(st.st_mode):
                warn.append("exported file %r is a directory in the clone" % rel)
                continue
            if stat.S_ISLNK(st.st_mode):
                os.unlink(full)                     # replaced by a regular file (typechange in the diff)
            else:
                mode = stat.S_IMODE(st.st_mode)       # keep the repository's mode (the VFS has no exec bits)
        except FileNotFoundError:
            pass
        if mode is None:
            mode = 0o755 if modes.get(p, 0) & 0o111 else 0o644
        fd = os.open(full, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, mode)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.chmod(full, mode)
    return warn


DEFAULT_BRANCH_TEMPS = [0.0, 0.35, 0.55, 0.75, 0.25, 0.45, 0.65, 0.85]


class BranchState:
    def __init__(self, idx, tid, temp, seed):
        self.idx = idx
        self.tid = tid
        self.temp = float(temp)
        self.seed = int(seed)
        self.status = "queued"
        self.turns = 0
        self.calls = []
        self.placements = {}
        self.final = None
        self.error = None
        self.stats = None
        self.export = agentd_host.WorkspaceExport()
        self.verify_passed = None
        self.verify_exit = None
        self.verify_out = None
        self.cancelled = False
        self._sent = False                # in agentd's task ring (AgentService._state_lock)
        self.wall_s = None
        self.t_done = None

    def terminal(self):
        return self.status in ("finished", "failed", "cancelled")

    def summary(self):
        return dict(
            branch=self.idx,
            tid=str(self.tid),
            temp=self.temp,
            seed=self.seed,
            status=self.status,
            turns=self.turns,
            calls=len(self.calls),
            placements=dict(self.placements),
            wall_s=self.wall_s,
            cancelled=self.cancelled,
            verify_passed=self.verify_passed,
            verify_exit=self.verify_exit,
            error=self.error,
        )


class Task:
    def __init__(self, tid, req):
        self.id = tid
        self.req = req
        self.owner = req.get("_tenant", "local")
        self.base_files = None           # inline files dict (zero host git required)
        self.k = int(req.get("branches") or 1)
        self.temps = list(req.get("temps") or DEFAULT_BRANCH_TEMPS[:self.k])
        self.verify_cmd = req.get("verify_cmd")
        self.verify_timeout_s = float(req.get("verify_timeout_s") or 30.0)
        self.branches = []               # list[BranchState] when k > 1
        self.winner_branch = None
        self.verify_passed = None
        self.verify_exit = None
        self.verify_out = None
        self.pass_wall_s = None
        self.status = "importing"
        self.t_created = time.time()
        self.t_submit = self.t_started = self.t_first_turn = self.t_final = self.t_done = None
        self.ring_index = None
        self._sent = self._cancel_on_submit = False   # AgentService._state_lock
        self.seed = 1 + secrets.randbelow(0xFFF0)    # sampling seed (16 bits in agentd; branch i: seed + i): the
                                                       # engine's noise depends on the seed, not on the task id
        self.turns = 0
        self.calls = []
        self.placements = {}
        self.final = None
        self.error = None
        self.stats = None
        self.sub_events = 0
        self.events = []                 # TURN/CALL/RESULT/FINAL/ERROR/STATS (FILE chunks are not kept here)
        self.export = agentd_host.WorkspaceExport()
        self.clone_dir = None
        self.task_dir = None
        self.commit = None
        self.imported = None
        self.skipped = []
        self.prompt_tokens = 0
        self.diff = {}                   # cached by binary flag
        self.apply_warnings = None
        self.ids = None                  # prompt ids (to find agentd's SUBMIT record)
        self.rid = None                  # agentd's engine request id for this task (learned from that record)
        self.cancel_requested = None
        self.cancel_seen = None          # agentd's lane showed CANCELLED while a jail/subagent call was outstanding
        self.pending = set()             # (turn, call) of CALL events (jail / subagent) without a RESULT yet
        self.t_last_event = None
        self.lock = threading.Lock()
        self.waiters = []                # (loop, asyncio.Event) of SSE readers

    def terminal(self):
        return self.status in ("finished", "failed", "cancelled")

    def notify(self):
        ws, self.waiters = self.waiters, []
        for loop, ev in ws:
            loop.call_soon_threadsafe(ev.set)

    def summary(self, full=True):
        d = dict(id=str(self.id), status=self.status, repo=self.req.get("repo"), ref=self.req.get("ref"),
                 commit=self.commit, profile=self.req.get("profile"), turns=self.turns, calls=len(self.calls),
                 placements=dict(self.placements), final=self.final, error=self.error,
                 created=self.t_created,
                 wall_s=round((self.t_done or time.time()) - self.t_submit, 3) if self.t_submit else None,
                 time_to_start_s=round(self.t_started - self.t_submit, 3) if self.t_started and self.t_submit else None,
                 time_to_first_turn_s=round(self.t_first_turn - self.t_submit, 3) if self.t_first_turn and self.t_submit else None,
                 prompt_tokens=self.prompt_tokens, subagent_events=self.sub_events,
                 engine_request_id=str(self.rid) if self.rid is not None else None,
                 workspace=dict(imported_files=self.imported[0] if self.imported else 0,
                                imported_bytes=self.imported[1] if self.imported else 0,
                                skipped=len(self.skipped),
                                export=self.export.summary if self.export.done else None))
        if self.stats:
            d["agentd_stats"] = self.stats
        if self.cancel_requested:
            d["cancel_requested"] = self.cancel_requested
        if self.k > 1 or self.verify_cmd:
            d["branching"] = dict(
                k=self.k,
                temps=self.temps,
                verify_cmd=self.verify_cmd,
                verify_passed=self.verify_passed,
                verify_exit=self.verify_exit,
                winner_branch=self.winner_branch,
                pass_wall_s=self.pass_wall_s,
                cancelled_branches=sum(1 for b in self.branches if b.cancelled),
                branches=[b.summary() for b in self.branches] if full else None,
            )
            if full and self.verify_out is not None:
                d["branching"]["verify_out"] = self.verify_out
        if full:
            d["calls_detail"] = self.calls
            d["skipped_files"] = [dict(path=p, reason=r) for p, r in self.skipped[:200]]
        return d


class AgentService:
    """Tasks on one agentd region. One background thread reads agentd's event ring (the only reader)."""

    def __init__(self, agd_name, tok_enc, enc_lock, lane, work_dir, max_new=4096, profile="offline",
                 max_file=1 << 20, max_binary=64 << 10, python=True, keep_tasks=512, keep_s=86400.0):
        self.cl = agentd_host.Client(agd_name)
        self.agd_name = agd_name
        self.system = tools_spec.SYSTEM + ("" if python else tools_spec.NO_PYTHON)
        self.tok, self.enc_lock, self.lane = tok_enc, enc_lock, lane
        self.work_dir = work_dir
        os.makedirs(work_dir, exist_ok=True)
        self.default_max_new, self.default_profile = max_new, profile
        self.max_file, self.max_binary = max_file, max_binary
        self.tasks = {}
        self._live = {}                                   # the tasks that have not ended (see live())
        # finished tasks are forgotten (record, workspace export, clone) beyond the newest keep_tasks or after keep_s
        # seconds: a long-running server otherwise grew in memory and on disk with every task (see _reap())
        self.keep_tasks, self.keep_s, self._t_reap = int(keep_tasks), float(keep_s), 0.0
        self._branch_map = {}                             # child branch tid -> (parent Task, branch_idx)
        self._submit_lock = threading.Lock()              # orders the writes into agentd's task ring
        self._state_lock = threading.Lock()               # short: submitted / cancel-requested flags (never waits)
        self._create_lock = threading.Lock()
        self._ids = iter(range(1, 1 << 24))
        self._base = secrets.randbits(24) << 24          # agentd task ids < 2^48 (subagent ids embed 55 bits)
        self._stop = False
        self._agd_lane = self.cl.r.g32("lane")
        self._agd_version = self.cl.r.g32("version")       # 1: engine request id = task id; 2: (generation << 32) | slot
        self._lane_head = None                            # peek position in agentd's engine lane (cancel tracking)
        self._req_seen = self._agd_req_tail()             # peek position in agentd's engine request ring
        self.th = threading.Thread(target=self._reader, name="agentd-events", daemon=True)
        self.th.start()

    # ---------------------------------------------------------------- create
    def create(self, req):
        """Validate, clone, import, tokenize and submit (blocking; run in a worker thread)."""
        if self.lane.error:
            raise TaskError("the engine stopped: %s" % self.lane.error, 503)
        prompt = req.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise TaskError("prompt (string) is required")
        repo = req.get("repo")
        if repo is not None and not isinstance(repo, str):
            raise TaskError("repo must be a string")
        profile = req.get("profile") or self.default_profile
        if profile not in PROFILES:
            raise TaskError("profile must be one of %s" % sorted(PROFILES))
        max_new = int(req.get("max_new") or self.default_max_new)
        if not 16 <= max_new <= 16384:
            raise TaskError("max_new must be in [16, 16384]")
        inline_files = req.get("files")
        if inline_files is not None and not isinstance(inline_files, dict):
            raise TaskError("files must be an object {path: content}")
        if repo and inline_files:
            raise TaskError("specify either repo or files, not both")
        if repo and inline_files is not None:            # {} with a repo: the repo's files
            inline_files = None
        skills = req.get("skills") or {}
        if not isinstance(skills, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in skills.items()):
            raise TaskError("skills must be an object {name: SKILL.md text}")
        branches = int(req.get("branches") or req.get("k") or 1)
        if not 1 <= branches <= 8:
            raise TaskError("branches must be in [1, 8]")
        raw_temps = req.get("temps")
        if raw_temps is not None:
            if not isinstance(raw_temps, list) or len(raw_temps) < branches:
                raise TaskError("temps must be a list of at least `branches` floats")
            temps = []
            for x in raw_temps[:branches]:
                try:
                    x = float(x) if not isinstance(x, bool) else None
                except (TypeError, ValueError):
                    x = None
                if x is None or not 0.0 <= x <= 65.0:    # NaN fails too
                    raise TaskError("temps must be numbers in [0, 65]")
                temps.append(x)
        else:
            temps = list(DEFAULT_BRANCH_TEMPS[:branches])
        verify_cmd = req.get("verify_cmd")
        if verify_cmd is not None and (not isinstance(verify_cmd, str) or not verify_cmd.strip()):
            raise TaskError("verify_cmd must be a non-empty string")
        if verify_cmd and len(verify_cmd.encode()) > agentd_host.VERIFY_CAP:
            raise TaskError("verify_cmd is longer than %d bytes" % agentd_host.VERIFY_CAP)
        verify_timeout_s = float(req.get("verify_timeout_s") or 30.0)
        if not 1.0 <= verify_timeout_s <= 300.0:
            raise TaskError("verify_timeout_s must be in [1, 300]")
        btids = [self._base | next(self._ids) for _ in range(branches)]
        tid = btids[0]
        t = Task(tid, dict(prompt=prompt, repo=repo, ref=req.get("ref"), profile=profile, max_new=max_new,
                           skills=sorted(skills), branches=branches, temps=temps, verify_cmd=verify_cmd,
                           verify_timeout_s=verify_timeout_s, _tenant=req.get("_tenant", "local")))
        if branches > 1:
            t.branches = [BranchState(i, btids[i], temps[i], 0 if temps[i] == 0.0 else t.seed + i) for i in range(branches)]
            for br in t.branches:
                self._branch_map[br.tid] = (t, br.idx)
        with self._create_lock:                  # counted with the record made, so a burst cannot pass the quota
            mt = req.get("_max_tasks")
            if mt is not None and sum(1 for x in self.live() if x.owner == t.owner) >= mt:
                for br in t.branches:
                    self._branch_map.pop(br.tid, None)
                raise TaskError("tenant task quota exceeded (%d)" % mt, 429)
            self.tasks[tid] = t
            self._live[tid] = t
        try:
            self._prepare_and_submit(t, prompt, repo, req.get("ref"), profile, max_new, skills, inline_files=inline_files)
        except Exception as ex:
            t.status, t.error, t.t_done = "failed", str(ex), time.time()
            for br in t.branches:
                self._branch_map.pop(br.tid, None)
            t.notify()
            if not t._sent and not any(br._sent for br in t.branches):
                self.tasks.pop(tid, None)            # the client gets no id for it: forget it and its clone
                self._live.pop(tid, None)
                if t.task_dir:
                    shutil.rmtree(t.task_dir, ignore_errors=True)
            raise
        return t

    def _prepare_and_submit(self, t, prompt, repo, ref, profile, max_new, skills, inline_files=None):
        files, note = {}, ""
        if repo:
            d = tempfile.mkdtemp(prefix="task-%d-" % t.id, dir=self.work_dir)
            t.task_dir = d
            t.clone_dir = os.path.join(d, "repo")
            src, t.commit = clone(repo, ref, t.clone_dir)
        r = self.cl.r
        skill_bytes = sum(len(("/skills/%s/SKILL.md" % k).encode()) + 8 + len(v.encode()) for k, v in skills.items())
        # task slot: header, prompt ids (4 B each), workspace image; keep room for the prompt (+ the import note)
        msgs0 = [{"role": "system", "content": self.system}, {"role": "user", "content": prompt}]
        with self.enc_lock:
            self.tok.segment_scope = ("agent", t.owner)    # the tokenizer's segment cache is per tenant
            n0 = len(self._ids_of(msgs0, True))
        budget = r.task_bytes - agentd_host.TASK_HDR - 4 * (n0 + 4096) - skill_bytes - 4096
        if budget < 4096:
            raise TaskError("the prompt is too large for a task slot (%d bytes)" % r.task_bytes)
        if inline_files is not None:
            files = {}
            for k, v in inline_files.items():
                rel = safe_rel(k)
                if rel is None:
                    raise TaskError("invalid inline file path: %r" % k)
                try:
                    files[rel] = v.encode("utf-8")
                except (AttributeError, UnicodeEncodeError):
                    raise TaskError("file contents must be text (UTF-8 strings): %r" % k) from None
            t.base_files = dict(files)
            t.imported = (len(files), sum(len(v) for v in files.values()))
            note = "\n\nThe workspace is loaded at /workspace (%d files)." % len(files)
        elif repo:
            files, t.skipped, used = import_files(t.clone_dir, budget, self.max_file, self.max_binary)
            t.imported = (len(files), sum(len(v) for v in files.values()))
            name = os.path.basename(repo.rstrip("/")) or repo
            if name.endswith(".git"):
                name = name[:-4]
            note = "\n\nThe repository %s (commit %s) is checked out at /workspace (%d files)." % (
                name, (t.commit or "")[:12], len(files))
            if t.skipped:
                shown = ", ".join("%s (%s)" % (p, why) for p, why in t.skipped[:20])
                note += " Not imported: %s%s." % (shown, " and %d more" % (len(t.skipped) - 20) if len(t.skipped) > 20 else "")
        msgs = [{"role": "system", "content": self.system}, {"role": "user", "content": prompt + note}]
        with self.enc_lock:
            self.tok.segment_scope = ("agent", t.owner)
            ids = self._ids_of(msgs, True)
            try:
                pre = self._ids_of(msgs[:1], False)
            except Exception:  # noqa: BLE001 - a template that needs a user turn (Qwen3.5): no shared-prefix checkpoint
                pre = []
        prefix_len = len(pre) if ids[:len(pre)] == pre else 0
        t.prompt_tokens = len(ids)
        t.ids = ids
        verify = (t.verify_cmd, t.verify_timeout_s) if t.verify_cmd else None
        need = agentd_host.TASK_HDR + 4 * len(ids) + len(agentd_host.ws_image(files, verify)) + skill_bytes
        if need > r.task_bytes:
            raise TaskError("task too large for a slot (%d > %d bytes)" % (need, r.task_bytes))
        with self._submit_lock:                  # may wait for room in agentd's task ring; cancel() never takes it
            t.ring_index = r.g64("task_tail")
            t.t_submit = time.time()
            t.status = "queued"
            temp0 = t.temps[0] if t.temps else 0.0
            units = [(br, br.tid, br.temp, br.seed) for br in t.branches] if t.k > 1 else \
                    [(None, t.id, temp0, 0 if temp0 == 0.0 else t.seed)]
            for br, tid, temp, seed in units:
                self.cl.submit(tid, ids, files, profile=profile, max_new=max_new, prefix_len=prefix_len,
                               skills=skills, temperature=temp, seed=seed, verify=verify)
                with self._state_lock:           # cancel() either sees this one sent or we see its request
                    (br or t)._sent = True
                    now = t._cancel_on_submit and self._agd_version >= 2
                    if now and br is not None:
                        br.cancelled = True
                if now:
                    self.cl.cancel(tid)
        t.notify()

    def _ids_of(self, msgs, gen):
        ids = self.tok.apply_chat_template(msgs, tools=tools_spec.TOOLS, tokenize=True, add_generation_prompt=gen,
                                           enable_thinking=False)
        if hasattr(ids, "keys"):
            ids = ids["input_ids"]
        return list(ids)

    # ---------------------------------------------------------------- events
    def _reader(self):
        idle = 0
        while not self._stop:
            try:
                evs = self.cl.events()
            except Exception as ex:  # noqa: BLE001
                print("agentd events reader:", repr(ex), flush=True)
                time.sleep(0.5)
                continue
            for e in evs:
                self._dispatch(e)
            try:
                self._scan_submits()
            except Exception as ex:  # noqa: BLE001 - only cancel depends on it
                print("agentd submit scan:", repr(ex), flush=True)
            self._track_queue()
            live = self.live()
            if self._agd_version < 2 and any(t.cancel_requested for t in live):
                self._track_cancels()
            if evs:
                idle = 0
                continue
            idle += 1
            busy = any(t.status != "importing" for t in live)
            if time.time() - self._t_reap > 10.0:
                self._reap()
            time.sleep(0.005 if busy and idle < 200 else 0.05)

    def _track_queue(self):
        head = None
        for t in self.live():
            if t.status == "queued":
                if head is None:
                    head = self.cl.r.g64("task_head")
                if head > t.ring_index:
                    t.status, t.t_started = "running", time.time()
                    t.notify()

    def _dispatch(self, e):
        bm = self._branch_map.get(e["task"])
        if bm is not None:
            self._dispatch_branch(bm[0], bm[1], e)
            return
        t = self.tasks.get(e["task"])
        if t is None:
            return
        now = time.time()
        k = e["kind"]
        t.t_last_event = now
        if t.status == "queued":
            t.status, t.t_started = "running", now
        if e.get("sub") is not None:                         # a subagent's own events
            t.sub_events += 1
            if k == "RESULT":
                t.calls.append(dict(turn=e["turn"], call=e["call"], place=e["place"], verdict=e["verdict"],
                                    exit=e["exit"], sub=True))
                t.placements[e["place"]] = t.placements.get(e["place"], 0) + 1
            t.events.append(self._ev(e, now, t))
            t.notify()
            return
        if k in ("FILE", "DELETED", "WSDONE"):
            t.export.feed(e)
            if k == "WSDONE":
                t.events.append(self._ev(e, now, t))
                t.notify()
            return
        if k == "CALL":
            t.pending.add((e["turn"], e["call"]))
        elif k == "RESULT":
            t.pending.discard((e["turn"], e["call"]))
            t.calls.append(dict(turn=e["turn"], call=e["call"], place=e["place"], verdict=e["verdict"], exit=e["exit"]))
            t.placements[e["place"]] = t.placements.get(e["place"], 0) + 1
        elif k in ("TURN", "FINAL"):
            t.turns = max(t.turns, e["turn"])
            t.t_first_turn = t.t_first_turn or now
            if k == "FINAL":
                t.final = _answer(e["payload"].decode("utf-8", "replace"))
                t.t_final = now
        elif k == "ERROR":
            t.error = e["payload"].decode("utf-8", "replace")
        elif k == "VERIFY":                                  # agentd ran verify_cmd on the GPU; STATS follows
            self._verify_result(t, e)
            if t.verify_passed:
                t.pass_wall_s = round(now - (t.t_submit or now), 3)
        elif k == "STATS":
            st = struct.unpack("<8I", e["payload"][:32])
            t.stats = dict(zip(["turns", "calls", "gpu", "jail", "net", "denied", "invalid"], st[:7]))
            if t.verify_cmd and t.verify_passed is None:
                t.verify_passed = False                      # it ended before its check could run (cancelled)
            t.t_done = now
            if t.cancel_requested:
                t.status = "cancelled"
                if t.error and "rejected" in t.error:     # agentd's message for the rejected RESUME after our cancel
                    t.error = "cancelled while waiting for a tool call; ended when it returned (workspace exported)"
            else:
                t.status = "failed" if t.error else "finished"
        t.events.append(self._ev(e, now, t))
        t.notify()

    @staticmethod
    def _verify_result(x, e):
        """x: Task or BranchState. exit 126: the GPU cannot run the command; 124: it ran out of time."""
        x.verify_exit = e["exit"]
        x.verify_out = e["payload"].decode("utf-8", "replace")[-2000:]
        x.verify_passed = e["exit"] == 0

    def _dispatch_branch(self, t, b, e):
        br = t.branches[b]
        now = time.time()
        k = e["kind"]
        t.t_last_event = now
        if t.status == "queued":
            t.status, t.t_started = "running", now
        if br.status == "queued":
            br.status = "running"
        if e.get("sub") is not None:
            t.sub_events += 1
            if k == "RESULT":
                br.calls.append(dict(turn=e["turn"], call=e["call"], place=e["place"], verdict=e["verdict"],
                                     exit=e["exit"], sub=True))
                br.placements[e["place"]] = br.placements.get(e["place"], 0) + 1
            ev = self._ev(e, now, t); ev["branch"] = b
            t.events.append(ev)
            t.notify()
            return
        if k in ("FILE", "DELETED", "WSDONE"):
            br.export.feed(e)
            if k == "WSDONE":
                ev = self._ev(e, now, t); ev["branch"] = b
                t.events.append(ev)
                t.notify()
            return
        if k == "RESULT":
            br.calls.append(dict(turn=e["turn"], call=e["call"], place=e["place"], verdict=e["verdict"], exit=e["exit"]))
            br.placements[e["place"]] = br.placements.get(e["place"], 0) + 1
        elif k in ("TURN", "FINAL"):
            br.turns = max(br.turns, e["turn"])
            t.t_first_turn = t.t_first_turn or now
            if k == "FINAL":
                br.final = _answer(e["payload"].decode("utf-8", "replace"))
        elif k == "ERROR":
            br.error = e["payload"].decode("utf-8", "replace")
        elif k == "VERIFY":                                  # agentd ran verify_cmd on the GPU; STATS follows
            self._verify_result(br, e)
            ev = self._ev(e, now, t); ev.update(branch=b, kind="BRANCH_VERIFY")
            t.events.append(ev)
            t.notify()
            return
        elif k == "STATS":
            st = struct.unpack("<8I", e["payload"][:32])
            br.stats = dict(zip(["turns", "calls", "gpu", "jail", "net", "denied", "invalid"], st[:7]))
            br.t_done = now
            br.wall_s = round(now - (t.t_submit or now), 3)
            br.status = "cancelled" if (br.cancelled or t.cancel_requested) else ("failed" if br.error else "finished")
            ev = self._ev(e, now, t); ev["branch"] = b
            t.events.append(ev)
            with t.lock:
                if not t.terminal():
                    if br.verify_passed and not br.cancelled and t.winner_branch is None:
                        self._select_winner_locked(t, b, verify_passed=True, verify_exit=br.verify_exit,
                                                   verify_out=br.verify_out)
                    elif not t.verify_cmd and br.status == "finished" and t.winner_branch is None:
                        self._select_winner_locked(t, b, verify_passed=None)
                    else:
                        self._maybe_finalize_branches_locked(t)
            t.notify()
            return
        ev = self._ev(e, now, t); ev["branch"] = b
        t.events.append(ev)
        t.notify()

    def _select_winner_locked(self, t, b, verify_passed=None, verify_exit=None, verify_out=None):
        now = time.time()
        br = t.branches[b]
        t.winner_branch = b
        t.verify_passed = verify_passed
        t.verify_exit = verify_exit
        t.verify_out = verify_out
        t.pass_wall_s = round(now - (t.t_submit or now), 3)
        t.export = br.export
        t.final = br.final
        t.turns = br.turns
        t.calls = list(br.calls)
        t.placements = dict(br.placements)
        t.stats = dict(br.stats) if br.stats else None
        t.error = br.error
        t.t_done = now
        t.status = "cancelled" if t.cancel_requested else "finished"
        cancelled = []
        for ob in t.branches:
            if ob.idx != b and not ob.terminal() and not ob.cancelled:
                ob.cancelled = True
                cancelled.append(ob.idx)
                if self._agd_version >= 2 and hasattr(self.cl, "cancel"):
                    self.cl.cancel(ob.tid)
        t.events.append(dict(
            kind="BRANCH_WINNER", branch=b, verify_passed=verify_passed,
            cancelled=cancelled, pass_wall_s=t.pass_wall_s,
            t=round(now - (t.t_submit or now), 3),
        ))

    def _maybe_finalize_branches_locked(self, t):
        if t.terminal():
            return
        if any(not br.terminal() for br in t.branches):
            return
        # All branches finished and none passed verify_cmd (or task was cancelled): pick best fallback
        pick = None
        if t.branches[0].export.done and t.branches[0].status == "finished":
            pick = t.branches[0]
        else:
            for br in t.branches:
                if br.export.done and br.status == "finished":
                    pick = br
                    break
            if pick is None:
                pick = t.branches[0]
        now = time.time()
        t.winner_branch = pick.idx
        t.verify_passed = False if t.verify_cmd else None
        t.verify_exit = pick.verify_exit
        t.verify_out = pick.verify_out
        t.export = pick.export
        t.final = pick.final
        t.turns = pick.turns
        t.calls = list(pick.calls)
        t.placements = dict(pick.placements)
        t.stats = dict(pick.stats) if pick.stats else None
        t.error = pick.error
        t.t_done = now
        t.status = "cancelled" if t.cancel_requested else ("finished" if pick.status == "finished" else "failed")

    @staticmethod
    def _ev(e, now, t):
        pl = e["payload"]
        d = dict(kind=e["kind"], turn=e["turn"], call=e["call"], place=e["place"], verdict=e["verdict"], exit=e["exit"],
                 t=round(now - (t.t_submit or now), 3))
        if e.get("sub") is not None:
            d["sub"] = str(e["sub"])
        if e["kind"] == "STATS":
            d["stats"] = dict(zip(["turns", "calls", "gpu", "jail", "net", "denied", "invalid"], struct.unpack("<7I", pl[:28])))
        elif e["kind"] == "WSDONE":
            d["export"] = dict(zip(["files", "deleted", "bytes", "dropped"], struct.unpack("<4I", pl[:16])))
        else:
            d["text"] = pl.decode("utf-8", "replace")[:8000]
            d["total"] = e["total"]
            if e["kind"] == "VERIFY":
                d["passed"] = e["exit"] == 0
        return d

    # ---------------------------------------------------------------- engine request ids (for cancel)
    def _agd_req_tail(self):
        from gcpu_core.abi import OFF
        return int(self.lane.c.u64[(OFF["lane_in"] + 16 * self._agd_lane) // 8])

    def _scan_submits(self):
        """Learn each task's engine request id from agentd's SUBMIT record in its engine lane (read-only peek; the
        record carries the task's prompt ids). agentd v1 uses the task id as the request id, v2 (in development)
        uses (generation << 32) | slot, which no event reports."""
        import numpy as np
        from gcpu_core.abi import REQ_SUBMIT
        c, g, L = self.lane.c, self.lane.c.geom, self._agd_lane
        tail = self._agd_req_tail()
        head = max(self._req_seen, tail - g["req_cap"])
        waiting = [t for t in self.live() if t.rid is None and t.ids and t.status in ("queued", "running")]
        for seq in range(head, tail):
            if not waiting:
                break
            off = (g["req_off"] + (L * g["req_cap"] + seq % g["req_cap"]) * g["req_rec_bytes"]) // 4
            w = c.u32[off: off + 32].copy()
            if int(w[1]) != REQ_SUBMIT or (int(w[4]) | (int(w[5]) << 32)) != seq:
                continue
            rid = int(w[2]) | (int(w[3]) << 32)
            if rid >> 63:                                  # a subagent
                continue
            n = int(w[6])
            toks = c.u32[off + 32: off + 32 + min(n, g["max_prompt"])].copy()
            if (int(c.u32[off + 4]) | (int(c.u32[off + 5]) << 32)) != seq:
                continue                                   # overwritten while we read it
            for t in sorted(waiting, key=lambda x: x.t_submit or 0):
                m = min(n, len(t.ids))
                if abs(n - len(t.ids)) <= 16 and np.array_equal(toks[:m], np.asarray(t.ids[:m], dtype=np.uint32)):
                    t.rid = rid
                    waiting.remove(t)
                    break
        self._req_seen = tail

    def _rid(self, t):
        if t.rid is not None:
            return t.rid
        return t.id if self._agd_version == 1 and t.status == "running" else None

    # ---------------------------------------------------------------- cancel
    def cancel(self, t):
        """agentd version >= 2 has its own cancel (Client.cancel): the task ends at once, also inside a tool call or
        while it is queued, always with an export (events ERROR, WSDONE, STATS).
        Version 1 has no cancel record: an engine CANCEL of the task's engine request, sent from the API lane (the
        id is learned from agentd's SUBMIT record), ends the current turn. (Engines that enforce request ownership
        per lane ignore that cross-lane CANCEL; they come with agentd >= 2.)"""
        if t.terminal():
            return False
        if self._agd_version >= 2 and hasattr(self.cl, "cancel"):
            t.cancel_requested = time.time()
            with self._state_lock:               # never held while a submit waits for room in the ring
                t._cancel_on_submit = True       # whatever is sent from now on is cancelled right after its submit
                if t.k > 1:
                    todo = [br for br in t.branches if br._sent and not br.terminal() and not br.cancelled]
                    for br in todo:
                        br.cancelled = True
                    todo = [br.tid for br in todo]
                else:
                    todo = [t.id] if t._sent else []
            for tid in todo:
                self.cl.cancel(tid)
            t.notify()
            return True
        if t.status in ("queued", "importing"):
            # still in agentd's task ring: the engine request does not exist yet; the reader keeps cancelling
            pass
        if self._lane_head is None or not any(x.cancel_requested for x in self.live()):
            self._lane_head = self._agd_tail()
        t.cancel_requested = time.time()
        rid = self._rid(t)
        if rid is not None:                     # else: not submitted to the engine yet; the reader cancels it then
            self.lane.cancel(rid)
            t._last_cancel = time.time()
        t.notify()
        return True

    def fail(self, why):
        """agentd is gone: end every open task with an error."""
        self._stop = True
        for t in self.live():
            with t.lock:
                if not t.terminal():
                    t.error, t.status, t.t_done = why, "failed", time.time()
                    t.events.append(dict(kind="ERROR", text=why, t=round(t.t_done - (t.t_submit or t.t_done), 3)))
            t.notify()

    def live(self):
        """The tasks that have not ended. The events reader walks these every few ms (and the quota counts them):
        walking every task the server ever had made its CPU time grow with the server's age."""
        out = []
        for tid, t in list(self._live.items()):
            if t.terminal():
                self._live.pop(tid, None)
            else:
                out.append(t)
        return out

    def _agd_tail(self):
        from gcpu_core.abi import OFF
        return int(self.lane.c.u64[(OFF["lane_out"] + 16 * self._agd_lane) // 8 + 1])

    def _track_cancels(self):
        """Peek (read-only) at agentd's engine lane for CANCELLED answers to our cancels; re-send the cancel while
        the task has not reached the engine yet."""
        from gcpu_core.abi import TOK_CANCELLED
        c = self.lane.c
        tail = self._agd_tail()
        cap = c.geom["tok_cap"]
        head = max(self._lane_head or tail, tail - cap)
        if tail > head:
            import numpy as np
            from gcpu_core.abi import TOK_DTYPE, OFF  # noqa: F401
            ring = np.frombuffer(c.mm, TOK_DTYPE, count=cap, offset=c.geom["tok_off"] + 32 * cap * self._agd_lane)
            seqs = np.arange(head, tail, dtype=np.uint64)
            recs = ring[(seqs % np.uint64(cap)).astype(np.int64)]
            ok = recs["seq"] == seqs                       # skip records overwritten meanwhile
            by_rid = {self._rid(t): t for t in self.live() if t.cancel_requested}
            by_rid.pop(None, None)
            for rid, fl in zip(recs["req_id"][ok].tolist(), recs["flags"][ok].tolist()):
                t = by_rid.get(rid)
                # agentd also cancels its own request after a task's FINAL/ERROR (to free its KV): not ours
                if t is not None and t.cancel_requested and fl & TOK_CANCELLED and not t.terminal() \
                        and t.t_final is None and t.error is None:
                    if t.pending:
                        # waiting for the jail or a subagent: agentd ignores the CANCELLED answer; when the call
                        # returns, its RESUME is rejected and the task ends with ERROR + export + STATS
                        t.cancel_seen = time.time()
                    else:
                        self._mark_cancelled(t)
        self._lane_head = tail
        now = time.time()
        for t in self.live():
            # the race where the call returned (and the turn resumed) just before the cancel: then agentd freed the
            # slot silently; nothing more will come
            if t.cancel_seen and not t.terminal() and not t.pending and now - (t.t_last_event or 0) > 2.0:
                self._mark_cancelled(t)
        for t in self.live():
            rid = self._rid(t)
            if t.cancel_requested and not t.terminal() and rid is not None and now - getattr(t, "_last_cancel", 0) > 0.5:
                t._last_cancel = now
                self.lane.cancel(rid)

    @staticmethod
    def _mark_cancelled(t):
        t.status, t.t_done = "cancelled", time.time()
        t.error = "cancelled while generating (no workspace export)"
        t.events.append(dict(kind="CANCELLED", t=round(t.t_done - (t.t_submit or t.t_done), 3)))
        t.notify()

    # ---------------------------------------------------------------- export
    def diff(self, t, binary=False):
        if not t.terminal():
            raise TaskError("task is %s; the diff is available when it ends" % t.status, 409)
        if not t.clone_dir and t.base_files is None:
            raise TaskError("task has no repository or workspace files", 404)
        if not t.export.done:
            raise TaskError("no workspace export for this task (%s)" % (t.error or t.status), 409)
        with t.lock:
            if binary in t.diff:
                return t.diff[binary]
            if not t.clone_dir and t.base_files is not None:
                # Host-git-free diff via gpu_diff.py (zero host subprocesses)
                exp_files = {safe_rel(k): v for k, v in t.export.files.items()
                             if safe_rel(k) and (safe_rel(k) in t.base_files or not _is_transient_artifact(safe_rel(k)))}
                exp_del = [safe_rel(p) for p in t.export.deleted
                           if safe_rel(p) and (safe_rel(p) in t.base_files or not _is_transient_artifact(safe_rel(p)))]
                text = gpu_diff.unified_diff(t.base_files, exp_files, exp_del)
                adds = sorted(p for p in exp_files if p not in t.base_files)
                dels = sorted(exp_del)
                mods = sorted(p for p in exp_files if p in t.base_files and t.base_files[p] != exp_files[p])
                changed = [dict(status="A", path=p) for p in adds] + [dict(status="M", path=p) for p in mods] + \
                          [dict(status="D", path=p) for p in dels]
                res = dict(diff=text, files=changed, added=adds, deleted=dels, binary=[], commit=None,
                           export=t.export.summary, warnings=[])
                t.diff[binary] = res
                return res
            if t.apply_warnings is None:
                t.apply_warnings = apply_export(t.clone_dir, t.export.files, t.export.modes, t.export.deleted)
                git(["add", "-A"], cwd=t.clone_dir)
            base = ["diff", "--cached", "--no-color", "--no-ext-diff", "--no-textconv", "--no-renames", "--full-index"]
            text = git(base + (["--binary"] if binary else []), cwd=t.clone_dir).stdout.decode("utf-8", "surrogateescape")
            ns = git(["diff", "--cached", "--numstat", "--no-renames", "-z"], cwd=t.clone_dir).stdout.decode("utf-8", "surrogateescape")
            st = git(["diff", "--cached", "--name-status", "--no-renames", "-z"], cwd=t.clone_dir).stdout.decode("utf-8", "surrogateescape")
            bins, adds, dels = [], [], []
            for rec in ns.split("\0"):
                if rec.startswith("-\t-\t"):
                    bins.append(rec[4:])
            parts = st.split("\0")
            changed = []
            for i in range(0, len(parts) - 1, 2):
                s, p = parts[i], parts[i + 1]
                changed.append(dict(status=s, path=p))
                (adds if s == "A" else dels if s == "D" else []).append(p)
            res = dict(diff=text, files=changed, added=adds, deleted=dels, binary=bins, commit=t.commit,
                       export=t.export.summary, warnings=t.apply_warnings)
            t.diff[binary] = res
            return res

    def delete(self, t):
        """Forget a finished task and remove its clone."""
        if not t.terminal():
            raise TaskError("task is %s; cancel it first or wait until it ends" % t.status, 409)
        self.tasks.pop(t.id, None)
        self._live.pop(t.id, None)
        for br in t.branches:
            self._branch_map.pop(br.tid, None)
        if t.task_dir:
            shutil.rmtree(t.task_dir, ignore_errors=True)

    def _reap(self, now=None):
        """Forget finished tasks beyond the newest keep_tasks, and those finished more than keep_s seconds ago (their
        clones too). Returns how many were forgotten."""
        now = time.time() if now is None else now
        self._t_reap = now
        done = sorted((t for t in list(self.tasks.values()) if t.terminal()), key=lambda t: t.t_done or t.t_created)
        old = [t for t in done if now - (t.t_done or t.t_created) > self.keep_s]
        over = done[:max(0, len(done) - self.keep_tasks)]
        gone = {t.id: t for t in old + over}
        for t in gone.values():
            self.tasks.pop(t.id, None)
            self._live.pop(t.id, None)
            for br in t.branches:
                self._branch_map.pop(br.tid, None)
            if t.task_dir:
                shutil.rmtree(t.task_dir, ignore_errors=True)
        return len(gone)

    def close(self, remove_dirs=True):
        self._stop = True
        self.th.join(timeout=2)
        if remove_dirs:
            shutil.rmtree(self.work_dir, ignore_errors=True)


def _answer(text):
    """The final answer without its reasoning."""
    i = text.rfind("</think>")
    if i >= 0:
        text = text[i + len("</think>"):]
    return text.strip()


def new_request_id():
    return uuid.uuid4().hex
