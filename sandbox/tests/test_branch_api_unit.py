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
        assert [kw["seed"] for _, kw in fake.submitted] == [0, 102, 103, 104]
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
        print("[PASS 1/3] K=4 branching: branch 2 verified PASS, branches 1 & 3 early-cancelled, unified diff exact")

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
        print("[PASS 2/3] Fallback selection when all branches fail verify_cmd -> clean branch 0 diff")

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
        print("[PASS 3/3] Single attempt: the check's result is the task's")
    finally:
        svc.close()
        agent_api.agentd_host.Client = orig_client


if __name__ == "__main__":
    run_tests()
