#!/usr/bin/env python3
"""Fast CPU unit tests for first-class K-way GPU branching in agent_api.py + gcpu_sdk.py."""
import os
import struct
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (os.path.join(ROOT, "core"), os.path.join(ROOT, "sandbox", "py"), os.path.join(ROOT, "sandbox", "py", "frontend")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import agent_api


class _FakeRegion:
    def __init__(self):
        self.task_bytes = 8 << 20
        self._tail = 0

    def g32(self, k):
        return {"lane": 0, "version": 2}[k]

    def g64(self, k):
        return self._tail


class _FakeClient:
    def __init__(self):
        self.r = _FakeRegion()
        self.submitted = []
        self.cancelled = []
        self._evs = []
        self._lock = threading.Lock()

    def submit(self, task_id, ids, files, **kw):
        with self._lock:
            self.r._tail += 1
            self.submitted.append((task_id, kw))

    def cancel(self, task_id):
        with self._lock:
            self.cancelled.append(task_id)

    def push_events(self, evs):
        with self._lock:
            self._evs.extend(evs)

    def events(self):
        with self._lock:
            out, self._evs = self._evs, []
            return out


class _FakeTok:
    def apply_chat_template(self, msgs, **kw):
        return [1, 2, 3, 4, 5] if len(msgs) == 1 else [1, 2, 3, 4, 5, 6, 7, 8]


class _FakeLane:
    error = None

    class _C:
        geom = {"req_cap": 64, "req_off": 4096, "req_rec_bytes": 256, "max_prompt": 1024}
        u64 = [0] * 1024
    c = _C()


def _mk_file_ev(tid, path, content: bytes):
    pb = path.encode()
    pl = struct.pack("<I", len(pb)) + pb + struct.pack("<III", len(content), 0, 0o644) + content
    return dict(task=tid, sub=None, kind="FILE", turn=1, call=0, place="GPU", verdict="allow", exit=0, total=len(pl), payload=pl)


def _mk_wsdone(tid, nfiles=1):
    pl = struct.pack("<IIII", nfiles, 0, 10, 0)
    return dict(task=tid, sub=None, kind="WSDONE", turn=1, call=0, place="GPU", verdict="allow", exit=0, total=len(pl), payload=pl)


def _mk_verify(tid, code, text=""):
    pl = text.encode()
    return dict(task=tid, sub=None, kind="VERIFY", turn=2, call=0, place="GPU", verdict="ok", exit=code, total=len(pl), payload=pl)


def _mk_final(tid, text):
    pl = text.encode()
    return dict(task=tid, sub=None, kind="FINAL", turn=2, call=0, place="GPU", verdict="allow", exit=0, total=len(pl), payload=pl)


def _mk_stats(tid, turns=2, calls=3, gpu=3):
    pl = struct.pack("<8I", turns, calls, gpu, 0, 0, 0, 0, 0)
    return dict(task=tid, sub=None, kind="STATS", turn=turns, call=0, place="GPU", verdict="allow", exit=0, total=len(pl), payload=pl)


def _no_host_process(*a, **k):
    raise AssertionError("the agent API started a host process: %r" % (a,))


def run_tests():
    # verify_cmd runs model-written code: it must never reach the host (agentd runs it on the GPU)
    agent_api.subprocess.run = agent_api.subprocess.Popen = _no_host_process
    orig_client = agent_api.agentd_host.Client
    fake = _FakeClient()
    agent_api.agentd_host.Client = lambda name: fake
    wd = tempfile.mkdtemp(prefix="gcpu-bunit-")
    svc = agent_api.AgentService("fake-agd", _FakeTok(), threading.Lock(), _FakeLane(), wd, profile="gpu-only")
    try:
        # 1. K=4 branching where branch 0 fails verify_cmd and branch 2 passes -> early-cancels branches 1 and 3!
        t = svc.create({
            "prompt": "Fix calc.py so add(2,3)==5",
            "files": {"calc.py": "def add(a,b): return a-b\n"},
            "branches": 4,
            "verify_cmd": "python3 -c 'import calc; assert calc.add(2,3)==5'",
        })
        assert len(fake.submitted) == 4
        assert [kw["temperature"] for _, kw in fake.submitted] == [0.0, 0.35, 0.55, 0.75]
        seeds = [kw["seed"] for _, kw in fake.submitted]      # greedy: 0; the others: the task's seed + branch
        assert seeds[0] == 0 and seeds[1] > 0 and seeds[2:] == [seeds[1] + 1, seeds[1] + 2], seeds
        tids = [tid for tid, _ in fake.submitted]
        assert all(kw["verify"] == ("python3 -c 'import calc; assert calc.add(2,3)==5'", 30.0) for _, kw in fake.submitted)

        # Branch 0 finishes first with wrong fix -> fails verify_cmd
        fake.push_events([
            _mk_file_ev(tids[0], "calc.py", b"def add(a,b): return a*b\n"),
            _mk_wsdone(tids[0]),
            _mk_final(tids[0], "wrong fix"),
            _mk_verify(tids[0], 1, "AssertionError"),
            _mk_stats(tids[0]),
        ])
        time.sleep(0.3)
        assert not t.terminal(), "task should still wait for passing branch after branch 0 fails verify"

        # Branch 2 finishes with correct fix -> passes verify_cmd and immediately cancels branches 1 & 3!
        fake.push_events([
            _mk_file_ev(tids[2], "calc.py", b"def add(a,b): return a+b\n"),
            _mk_wsdone(tids[2]),
            _mk_final(tids[2], "fixed add to return a+b"),
            _mk_verify(tids[2], 0, "fine"),
            _mk_stats(tids[2]),
        ])
        for _ in range(100):
            if t.terminal():
                break
            time.sleep(0.05)
        assert t.terminal() and t.status == "finished"
        s = t.summary()
        assert s["branching"]["winner_branch"] == 2, s["branching"]
        assert s["branching"]["verify_passed"] is True, s["branching"]
        assert s["branching"]["cancelled_branches"] == 2, s["branching"]  # branches 1 and 3
        assert set(fake.cancelled) == {tids[1], tids[3]}, fake.cancelled
        assert t.summary(True)["branching"]["verify_out"] == "fine"
        assert [(e["branch"], e["passed"]) for e in t.events if e["kind"] == "BRANCH_VERIFY"] == [(0, False), (2, True)]
        d = svc.diff(t)
        assert "+def add(a,b): return a+b" in d["diff"], d["diff"]
        print("[PASS 1/6] K=4 branching: branch 2 verified PASS, branches 1 & 3 early-cancelled, unified diff exact")

        # 2. Fallback when all branches fail verify_cmd -> picks branch 0 cleanly
        fake.submitted.clear(); fake.cancelled.clear()
        t2 = svc.create({
            "prompt": "Impossible test",
            "files": {"x.py": "VAL=1\n"},
            "branches": 2,
            "verify_cmd": "python3 -c 'import x; assert x.VAL==999'",
        })
        tids2 = [tid for tid, _ in fake.submitted]
        for tid in tids2:
            fake.push_events([
                _mk_file_ev(tid, "x.py", b"VAL=2\n"),
                _mk_wsdone(tid),
                _mk_final(tid, "tried VAL=2"),
                _mk_verify(tid, 1),
                _mk_stats(tid),
            ])
        for _ in range(100):
            if t2.terminal():
                break
            time.sleep(0.05)
        assert t2.terminal() and t2.status == "finished"
        assert t2.summary()["branching"]["verify_passed"] is False
        assert t2.summary()["branching"]["winner_branch"] == 0
        assert "+VAL=2" in svc.diff(t2)["diff"]
        print("[PASS 2/6] Fallback selection when all branches fail verify_cmd -> clean branch 0 diff")

        # 3. One attempt: passed, failed, and cancelled before its check ran
        for code, want in ((0, True), (126, False), (None, False)):
            fake.submitted.clear()
            t3 = svc.create({"prompt": "x", "files": {"x.py": "VAL=1\n"}, "verify_cmd": "python3 x.py", "verify_timeout_s": 5})
            tid, kw = fake.submitted[0]
            assert kw["verify"] == ("python3 x.py", 5.0)
            fake.push_events([_mk_final(tid, "done"), _mk_wsdone(tid)] + ([_mk_verify(tid, code)] if code is not None else []) + [_mk_stats(tid)])
            for _ in range(100):
                if t3.terminal():
                    break
                time.sleep(0.05)
            b = t3.summary(True)["branching"]
            assert t3.status == "finished" and b["verify_passed"] is want and b["verify_exit"] == code, b
        try:
            svc.create({"prompt": "x", "files": {}, "verify_cmd": "x" * 5000})
            raise SystemExit("a too long verify_cmd was accepted")
        except agent_api.TaskError:
            pass
        print("[PASS 3/6] Single attempt: the check's result is the task's")
    finally:
        svc.close()
        agent_api.agentd_host.Client = orig_client
    run_input_tests()


class _FullRingClient(_FakeClient):
    """agentd's task ring has room for `room` tasks; submit waits for room like agentd_host.Client.submit."""
    def __init__(self, room):
        super().__init__()
        self.room = room

    def submit(self, task_id, ids, files, **kw):
        while len(self.submitted) >= self.room:
            time.sleep(0.01)
        super().submit(task_id, ids, files, **kw)


def run_input_tests():
    import math
    orig_client = agent_api.agentd_host.Client
    fake = _FullRingClient(room=2)
    agent_api.agentd_host.Client = lambda name: fake
    wd = tempfile.mkdtemp(prefix="gcpu-bunit-")
    svc = agent_api.AgentService("fake-agd", _FakeTok(), threading.Lock(), _FakeLane(), wd, profile="gpu-only")
    try:
        # cancel never waits for room in agentd's ring (it ran in the server's event loop and froze every endpoint)
        t1 = svc.create({"prompt": "a", "files": {"a": "1"}, "branches": 2})
        th = threading.Thread(target=lambda: svc.create({"prompt": "b", "files": {"a": "1"}}), daemon=True)
        th.start()
        time.sleep(0.2)                                    # the second create now waits for room
        t0 = time.monotonic()
        assert svc.cancel(t1)
        assert time.monotonic() - t0 < 0.1, "cancel waited for the ring"
        assert set(fake.cancelled) == {tid for tid, _ in fake.submitted[:2]}, fake.cancelled
        t2 = next(t for t in svc.tasks.values() if t.id != t1.id)
        assert svc.cancel(t2) and not t2._sent            # not in the ring yet: cancelled right after its submit
        fake.room = 3
        th.join(5)
        assert fake.cancelled[-1] == t2.id, fake.cancelled
        print("[PASS 4/6] cancel does not wait for a full ring; a task still waiting is cancelled once submitted")

        # bad temps are refused before any branch is submitted; contents are text; a failed create leaves nothing
        fake.room = 1 << 30
        n0, tasks0 = len(fake.submitted), len(svc.tasks)
        for bad in ({"temps": [0, float("nan")], "branches": 2}, {"temps": [0, math.inf], "branches": 2},
                    {"temps": [0, "x"], "branches": 2}, {"temps": [0, 70], "branches": 2},
                    {"files": {"a.txt": 5}}, {"files": {"a.txt": None}}, {"files": {"a.txt": "\ud800"}}):
            req = dict({"prompt": "x", "files": {"a": "1"}}, **bad)
            try:
                svc.create(req)
                raise SystemExit("accepted: %r" % bad)
            except agent_api.TaskError:
                pass
        assert len(fake.submitted) == n0 and len(svc.tasks) == tasks0, (len(fake.submitted), n0, len(svc.tasks), tasks0)
        print("[PASS 5/6] bad temps / file contents: 400 before anything reaches agentd, no task record left")

        # K > 1 where every branch errored: failed, as with one attempt; the tenant quota holds under a burst
        err = b"Error: the engine rejected the next turn (the context is full); the task was stopped."
        t3 = svc.create({"prompt": "x", "files": {"a": "1"}, "branches": 2})
        for br in t3.branches:
            fake.push_events([dict(task=br.tid, sub=None, kind="ERROR", turn=1, call=0, place="GPU", verdict="allow",
                                   exit=0, total=len(err), payload=err), _mk_wsdone(br.tid), _mk_stats(br.tid)])
        for _ in range(100):
            if t3.terminal():
                break
            time.sleep(0.05)
        assert t3.status == "failed", t3.status
        live = sum(1 for t in svc.tasks.values() if t.owner == "acme" and not t.terminal())
        ok, refused = [], []

        def one():
            try:
                ok.append(svc.create({"prompt": "x", "files": {"a": "1"}, "_tenant": "acme", "_max_tasks": 3}))
            except agent_api.TaskError as ex:
                refused.append(ex.code)
        ths = [threading.Thread(target=one) for _ in range(12)]
        [x.start() for x in ths]
        [x.join() for x in ths]
        assert live == 0 and len(ok) == 3 and refused == [429] * 9, (live, len(ok), refused)
        print("[PASS 6/6] all branches failed -> failed; 12 concurrent creates with a quota of 3 -> 3 tasks, 9 refused")
    finally:
        svc.close()
        agent_api.agentd_host.Client = orig_client


def run_live_tests():
    """The events reader (every 5-50 ms) and the quota walk only the tasks that have not ended: walking every task
    the server ever had made its CPU time grow with the server's age."""
    orig_client = agent_api.agentd_host.Client
    fake = _FakeClient()
    agent_api.agentd_host.Client = lambda name: fake
    wd = tempfile.mkdtemp(prefix="gcpu-live-")
    svc = agent_api.AgentService("fake-agd", _FakeTok(), threading.Lock(), _FakeLane(), wd, profile="gpu-only")
    try:
        ts = [svc.create({"prompt": "task %d" % i, "files": {"a.py": "x = 1\n"}}) for i in range(50)]
        for t in ts[:45]:
            t.status = "finished"
        live = svc.live()
        assert {t.id for t in live} == {t.id for t in ts[45:]}, [t.id for t in live]
        assert len(svc._live) == 5 and len(svc.tasks) == 50, (len(svc._live), len(svc.tasks))
        svc.delete(ts[0])
        assert len(svc.tasks) == 49 and ts[0].id not in svc._live
        print("[PASS 7/7] 50 tasks, 45 ended: the reader walks the 5 open ones; the API still lists all of them")
    finally:
        svc.close()
        agent_api.agentd_host.Client = orig_client


def run_reap_tests():
    """Finished tasks are forgotten beyond the newest keep_tasks and after keep_s (their task folders too); open tasks
    never are: a long-running server used to keep every task's record, export and clone."""
    orig_client = agent_api.agentd_host.Client
    fake = _FakeClient()
    agent_api.agentd_host.Client = lambda name: fake
    wd = tempfile.mkdtemp(prefix="gcpu-reap-")
    svc = agent_api.AgentService("fake-agd", _FakeTok(), threading.Lock(), _FakeLane(), wd, profile="gpu-only",
                                 keep_tasks=5, keep_s=3600.0)
    try:
        ts = [svc.create({"prompt": "task %d" % i, "files": {"a.py": "x = 1\n"}}) for i in range(22)]
        now = time.time()
        for i, t in enumerate(ts[:20]):
            t.status, t.t_done = "finished", now - 100 + i
            t.task_dir = tempfile.mkdtemp(dir=wd)
        dirs = [t.task_dir for t in ts[:20]]
        assert svc._reap(now) == 15 and len(svc.tasks) == 7, len(svc.tasks)
        assert {t.id for t in svc.tasks.values()} == {t.id for t in ts[15:]}          # the newest 5 and the 2 open ones
        assert not any(os.path.exists(d) for d in dirs[:15]) and all(os.path.exists(d) for d in dirs[15:])
        assert svc._reap(now + 3700) == 5 and {t.id for t in svc.tasks.values()} == {ts[20].id, ts[21].id}
        print("[PASS] retention: 20 finished + 2 open, keep 5: the 15 oldest forgotten (folders removed); after keep_s "
              "only the open ones")
    finally:
        svc.close()
        agent_api.agentd_host.Client = orig_client


if __name__ == "__main__":
    run_tests()
    run_live_tests()
    run_reap_tests()
