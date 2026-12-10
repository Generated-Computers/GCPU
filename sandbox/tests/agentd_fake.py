"""agentd against a fake engine (no model): the engine side is played from Python with scripted model turns.

Checks the device-side lane protocol (request records + checksums, token ring), turn parsing, GPU tool
execution, the jail escalation path (real jail worker) and the RESUME tokens: every RESUME agentd sends must be
identical to the host build of the same agent code given the same turns, workspace and jail outputs.
usage: venv-vllm032/bin/python agentd_fake.py TOKENIZER_DIR [--gpu 6]
"""
import ctypes
import mmap
import os
import struct
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SBX = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(SBX, "py"))
import agentd_host  # noqa: E402

M = 0xFFFFFFFF


def fmix32(h):
    h &= M; h ^= h >> 16; h = (h * 0x85EBCA6B) & M; h ^= h >> 13; h = (h * 0xC2B2AE35) & M; h ^= h >> 16
    return h


def check(words):
    return fmix32(sum(fmix32((w ^ ((i * 0x9E3779B9) & M)) & M) for i, w in enumerate(words)) & M)


class FakeEngine:
    NLANES, REQ_CAP, TOK_CAP, MAX_PROMPT = 2, 64, 16384, 32767

    def __init__(self, name):
        self.rec_bytes = (128 + 4 * self.MAX_PROMPT + 63) // 64 * 64
        self.req_off = 4096
        self.tok_off = self.req_off + self.NLANES * self.REQ_CAP * self.rec_bytes
        self.bytes = self.tok_off + self.NLANES * self.TOK_CAP * 32
        path = "/dev/shm/" + name
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
        os.ftruncate(fd, self.bytes)
        self.mm = mmap.mmap(fd, self.bytes)
        os.close(fd)
        self.path = path
        g = [0x55504347, 7, self.REQ_CAP, self.rec_bytes, self.TOK_CAP, 32, self.req_off, self.tok_off,
             self.MAX_PROMPT, 248077, 32768, 4, 16, 1000, 0, self.NLANES]
        struct.pack_into("<16I", self.mm, 0, *g)
        for c in range(self.NLANES):
            struct.pack_into("<QQ", self.mm, 128 + 16 * c, 0, 0xFFFFFFFFFFFFFFFF)   # req_tail, tok_head = OFF
            struct.pack_into("<QQ", self.mm, 1152 + 16 * c, 0, 0)                    # req_head, tok_tail
        struct.pack_into("<I", self.mm, 2184, 1)                                     # state RUNNING
        self.ptr = ctypes.addressof(ctypes.c_char.from_buffer(self.mm))

    def lane_req(self, lane):
        """Next complete request record of `lane`, or None."""
        tail, = struct.unpack_from("<Q", self.mm, 128 + 16 * lane)
        head, = struct.unpack_from("<Q", self.mm, 1152 + 16 * lane)
        if head >= tail:
            return None
        off = self.req_off + (lane * self.REQ_CAP + head % self.REQ_CAP) * self.rec_bytes
        w = np.frombuffer(self.mm, np.uint32, 32, off)
        n = int(w[6])
        toks = np.frombuffer(self.mm, np.uint32, n, off + 128).tolist()
        assert w[0] == 0x51455247, "bad magic"
        assert (int(w[4]) | (int(w[5]) << 32)) == head, "bad lap tag"
        assert int(w[24]) == check(w[:24].tolist() + toks), "bad record checksum"
        struct.pack_into("<Q", self.mm, 1152 + 16 * lane, head + 1)
        return dict(type=int(w[1]), req_id=int(w[2]) | (int(w[3]) << 32), max_new=int(w[7]), park=bool(w[20] & 1),
                    eos=w[12:12 + int(w[10])].tolist(), tokens=toks)

    def emit(self, lane, req_id, tokens, flags_last):
        tail, = struct.unpack_from("<Q", self.mm, 1152 + 16 * lane + 8)
        for i, t in enumerate(tokens):
            fl = flags_last if i == len(tokens) - 1 else 0
            seq = tail + i
            off = self.tok_off + (lane * self.TOK_CAP + seq % self.TOK_CAP) * 32
            ck = check([seq & M, req_id & M, i, t, fl])
            struct.pack_into("<QQIIII", self.mm, off, seq, req_id, i, t, fl, ck)
        struct.pack_into("<Q", self.mm, 1152 + 16 * lane + 8, tail + len(tokens))


def main(tokdir):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokdir)
    sbxt = os.path.join(SBX, "data", "qwen4.sbxt")

    def call(fn, **params):
        body = "".join("<parameter=%s>\n%s\n</parameter>\n" % (k, v) for k, v in params.items())
        return "<tool_call>\n<function=%s>\n%s</function>\n</tool_call>" % (fn, body)

    turns = [
        "Let me look at the project.\n" + call("bash", command="ls -la && head -3 README.md | tr a-z A-Z") +
        call("read", filePath="/workspace/src/app.py"),
        call("write", filePath="/workspace/src/util.py", content="def add(a, b):\n    return a + b\n") +
        call("edit", filePath="/workspace/src/app.py", oldString="print('hello')", newString="print('hello, sandbox')") +
        call("grep", pattern="def |print", include="*.py") + call("glob", pattern="**/*.py") +
        call("bash", command="mkdir -p data && seq 1 30000 > data/big.txt && rm README.md && wc -c data/big.txt"),
        call("skill", name="demo-skill") + call("skill", name="no-such-skill") +
        call("powershell", command="Get-ChildItem src | Select-Object Name, Length; Get-Content src\\app.py | Select-String hello"),
        call("bash", command="python3 -c \"import sys; print(sys.version_info[0] + 1)\"; ls src") +
        call("bash", command="sudo cat /etc/shadow") + call("read", filePath="/etc/passwd"),
        call("task", description="count python files", prompt="Count the Python files under /workspace/src and report them."),
        "All done: the app prints the new greeting and util.add exists.",
    ]
    child_turns = [call("glob", pattern="src/*.py"), "There are 2 Python files: src/app.py and src/util.py."]
    turn_ids = [tok(t + "<|im_end|>", add_special_tokens=False)["input_ids"] for t in turns]
    child_ids = [tok(t + "<|im_end|>", add_special_tokens=False)["input_ids"] for t in child_turns]
    files = {"README.md": b"# demo\nA tiny project.\nTODO: tests\n", "src/app.py": b"import os\nprint('hello')\n"}

    eng = FakeEngine("agentd_fake_engine")
    L = ctypes.CDLL(agentd_host.LIB)
    L.agentd_start.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32,
                               ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
    h = ctypes.c_void_p()
    lane = L.agentd_start(eng.ptr, b"agentd_fake", sbxt.encode(), 2, 0, 4096, 16 << 20, 32 << 20, 32768, ctypes.byref(h))
    assert lane >= 0, "agentd_start failed"
    wlog = os.path.join(SBX, "results", "agentd_fake_jail.jsonl")
    if os.path.exists(wlog):
        os.unlink(wlog)
    th = threading.Thread(target=agentd_host.jail_worker, args=("agentd_fake", wlog), daemon=True)
    th.start()
    cl = agentd_host.Client("agentd_fake")
    prefix = tok("<|im_start|>system\nYou are a coding agent.<|im_end|>\n", add_special_tokens=False)["input_ids"]
    prompt = prefix + tok("<|im_start|>user\nfix the app<|im_end|>\n<|im_start|>assistant\n<think></think>", add_special_tokens=False)["input_ids"]
    skills = {"demo-skill": "# Demo skill\nAlways run the tests before finishing."}
    cl.submit(7, prompt, files, profile="default", max_new=512, prefix_len=len(prefix), skills=skills)
    # host reference: the same agent code (host build) driven with the same turns, jail outputs and subagent answer
    H = ctypes.CDLL(os.path.join(SBX, "csrc", "libsbx_host.so"))
    assert H.sbx_agent_tok_load(sbxt.encode()) == 0
    H.sbx_agent_new.restype = ctypes.c_void_p
    ref = ctypes.c_void_p(H.sbx_agent_new((ctypes.c_uint32 * 10)(*agentd_host.PROFILES["default"]), agentd_host.DEFAULT_ALLOW.encode()))
    for p, d in files.items():
        pb = ("/workspace/" + p).encode()
        H.sbx_agent_put(ref, pb, len(pb), d, len(d))
    for nm, txt in skills.items():
        pb = ("/skills/%s/SKILL.md" % nm).encode()
        H.sbx_agent_put(ref, pb, len(pb), txt.encode(), len(txt.encode()))
    t0 = time.time()
    results = {"records": 0, "resume_match": 0, "resumes": 0, "child_submit_ok": None, "child_saw_parent_file": None}
    turn = cturn = 0
    jail_seen = 0
    child_id = None
    while time.time() - t0 < 120:
        r = eng.lane_req(lane)
        if r is None:
            time.sleep(0.001)
            continue
        results["records"] += 1
        is_child = r["req_id"] >> 63 == 1
        if is_child:
            if r["type"] == 1:              # the subagent's prompt: parent's prefix + the task as a user turn
                child_id = r["req_id"]
                want = prefix + tok("<|im_start|>user\nCount the Python files under /workspace/src and report them.<|im_end|>\n"
                                    "<|im_start|>assistant\n<think></think>", add_special_tokens=False)["input_ids"]
                results["child_submit_ok"] = r["tokens"] == want
            elif r["type"] == 3:            # the subagent's tool result, on the shared workspace
                txt = tok.decode(r["tokens"])
                results["child_saw_parent_file"] = "/workspace/src/util.py" in txt
                print("child resume:", txt.replace("\n", " | ")[:200])
            elif r["type"] == 2:
                print("child CANCEL (subagent finished)")
                continue
            if cturn < len(child_ids):
                eng.emit(lane, r["req_id"], child_ids[cturn], 1 | 2 | 32)
                cturn += 1
            continue
        if r["type"] == 1:                  # SUBMIT
            assert r["tokens"] == prompt and r["park"] and 248046 in r["eos"], "submit record content"
        elif r["type"] == 3:                # RESUME: compare with the host reference
            results["resumes"] += 1
            ids = (ctypes.c_int32 * len(turn_ids[turn - 1]))(*turn_ids[turn - 1])
            H.sbx_agent_begin_turn(ref, ids, len(turn_ids[turn - 1]))
            st = H.sbx_agent_run(ref)
            while st in (1, 3):
                if st == 3:                 # the subagent's answer, formatted like agentd does
                    child_task = (1 << 63) | ((7 & 0x7FFFFFFFFFFFFF) << 8) | 0     # agentd's id for task 7's first subagent
                    o = ("<task id=\"agent_%d\" state=\"completed\">\n<task_result>\n%s\n</task_result>\n</task>"
                         % (child_task & 0xFFFFFFFFFFFF, child_turns[-1])).encode()
                    st = H.sbx_agent_done(ref, o, len(o), 0)
                    continue
                import json
                lines = [json.loads(x) for x in open(wlog)]
                rec = lines[jail_seen]
                jail_seen += 1
                import jail
                wsf = {}
                for i in range(H.sbx_agent_nino(ref)):
                    pp, np_, dp, dn, fl = ctypes.c_void_p(), ctypes.c_uint32(), ctypes.c_void_p(), ctypes.c_uint32(), ctypes.c_uint32()
                    H.sbx_agent_ino(ref, i, ctypes.byref(pp), ctypes.byref(np_), ctypes.byref(dp), ctypes.byref(dn), ctypes.byref(fl))
                    path = ctypes.string_at(pp, np_.value)
                    if fl.value & 6 or not fl.value & 1 or path[:1] < b"\x08":
                        continue
                    wsf[path.decode()] = ctypes.string_at(dp, dn.value) if dn.value else b""
                jr = jail.Jail(limits={"disk": "64m"}).run("exec 2>&1; cd /workspace; " + rec["cmd"], files=wsf, shell="/bin/bash")
                o = jr["out"].encode()
                st = H.sbx_agent_done(ref, o, len(o), jr["exit"])
            buf = (ctypes.c_int32 * 200000)()
            n = H.sbx_agent_resume_ids(ref, 0, buf, 200000)
            want = list(buf[:n])
            same = want == r["tokens"]
            results["resume_match"] += same
            if not same:
                k = next((i for i in range(min(len(want), len(r["tokens"]))) if want[i] != r["tokens"][i]), None)
                print("RESUME DIFF turn", turn, "at", k, tok.decode(r["tokens"][max(0, (k or 0) - 10):(k or 0) + 10])[:300])
            print("turn %d resume: %d tokens, %s; tool outputs:\n%s" % (turn, len(r["tokens"]), "== host" if same else "!= host",
                  tok.decode(r["tokens"])[:700]))
        elif r["type"] == 2:                # CANCEL after the final answer
            print("CANCEL received (task finished)")
            break
        if turn < len(turn_ids):
            eng.emit(lane, r["req_id"], turn_ids[turn], 1 | 2 | 32)      # FINAL | EOS | PARKED
            turn += 1
    print(results)
    evs = cl.events()
    for _ in range(50):                      # the export follows FINAL; wait for WSDONE
        if any(e["kind"] == "WSDONE" for e in evs):
            break
        time.sleep(0.1)
        evs += cl.events()
    # workspace export (EV_FILE / EV_DELETED / EV_WSDONE) == the host reference's final workspace, diffed against the input
    ex = agentd_host.WorkspaceExport()
    for e in evs:
        if e["task"] == 7 and e["sub"] is None:
            ex.feed(e)
    ref_final = {}
    for i in range(H.sbx_agent_nino(ref)):
        pp, np_, dp, dn, fl = ctypes.c_void_p(), ctypes.c_uint32(), ctypes.c_void_p(), ctypes.c_uint32(), ctypes.c_uint32()
        H.sbx_agent_ino(ref, i, ctypes.byref(pp), ctypes.byref(np_), ctypes.byref(dp), ctypes.byref(dn), ctypes.byref(fl))
        path = ctypes.string_at(pp, np_.value)
        if fl.value & 6 or not fl.value & 1 or path[:1] < b"\x08":
            continue
        ref_final[path.decode()] = ctypes.string_at(dp, dn.value) if dn.value else b""
    want_files = {k: v for k, v in ref_final.items() if files.get(k) != v}
    want_deleted = sorted(k for k in files if k not in ref_final)
    results["export_ok"] = ex.done and ex.files == want_files and sorted(ex.deleted) == want_deleted
    print("workspace export:", ex.summary, sorted(ex.files), "deleted", ex.deleted, "== host" if results["export_ok"] else "!= host %r" % sorted(want_files))
    kinds = {}
    for e in evs:
        kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
    calls = [(e["turn"], e["call"], e["place"], e["verdict"], e["exit"]) for e in evs if e["kind"] == "RESULT"]
    print({"events": kinds, "agentd_stats": cl.r.stats()})
    print("calls (turn, call, placement, verdict, exit):", calls)
    # cancel: a second task, cancelled while it generates -> agentd cancels its request and ends it visibly
    cl.submit(9, prompt, {"a.txt": b"x\n"}, profile="default", max_new=64, prefix_len=len(prefix))
    t1, rec9 = time.time(), None
    while time.time() - t1 < 30 and rec9 is None:
        r = eng.lane_req(lane)
        if r is not None and r["type"] == 1:
            rec9 = r
        time.sleep(0.001)
    cancel_rec = None
    if rec9 is not None and hasattr(cl, "cancel"):
        eng.emit(lane, rec9["req_id"], tok("Let me", add_special_tokens=False)["input_ids"], 0)   # mid-turn
        cl.cancel(9)
        while time.time() - t1 < 30 and cancel_rec is None:
            r = eng.lane_req(lane)
            if r is not None and r["req_id"] == rec9["req_id"]:
                cancel_rec = r
            time.sleep(0.001)
    time.sleep(0.5)
    ev9 = [e["kind"] for e in cl.events() if e["task"] == 9]
    results["cancel_ok"] = (cancel_rec is not None and cancel_rec["type"] == 2 and ev9[-3:] == ["ERROR", "WSDONE", "STATS"])
    print("cancel: engine record", cancel_rec and cancel_rec["type"], "events", ev9, "ok" if results["cancel_ok"] else "FAILED")
    # attended approvals: a GPU-only task asks before running host commands; one approved (runs in the jail), one denied
    results["approval_ok"] = None
    if hasattr(cl, "approve"):
        cl.submit(11, prompt, {"a.txt": b"x\n"}, profile="attended", max_new=64, prefix_len=len(prefix))
        t2, rec11, asks, resume11 = time.time(), None, [], None
        while time.time() - t2 < 60 and resume11 is None:
            r = eng.lane_req(lane)
            if r is not None and r["type"] == 1 and rec11 is None:
                rec11 = r
                eng.emit(lane, r["req_id"], tok(call("bash", command="python3 -c 'print(6*7)'") + call("bash", command="sudo ls /root")
                                                 + "<|im_end|>", add_special_tokens=False)["input_ids"], 1 | 2 | 32)
            elif r is not None and rec11 is not None and r["req_id"] == rec11["req_id"] and r["type"] == 3:
                resume11 = r
            for e in cl.events():
                if e["task"] == 11 and e["kind"] == "ASK":
                    reason, _, cmd = e["payload"].partition(b"\0")
                    asks.append((e["call"], e["place"], cmd.decode()))
                    cl.approve(e["sub"] or e["task"], e["call"], allow=b"python3" in cmd)
            time.sleep(0.002)
        txt = tok.decode(resume11["tokens"]) if resume11 else ""
        results["approval_ok"] = len(asks) == 2 and "42" in txt and "the user denied this action" in txt
        print("approvals: asks", asks, "-> resume:", txt.replace("\n", " | ")[:300])
        if resume11:
            eng.emit(lane, resume11["req_id"], tok("Done.<|im_end|>", add_special_tokens=False)["input_ids"], 1 | 2 | 32)
            time.sleep(1.0)
    cl.r.stop()
    time.sleep(0.5)
    print("agentd stream status (0 = finished, 600 = still running, other = CUDA error):", L.agentd_query(h))
    os.unlink(eng.path)
    os.unlink("/dev/shm/agentd_fake")


if __name__ == "__main__":
    main(sys.argv[1])
