"""Conventional-stack harness of the agentic correctness benchmark: vLLM 0.32 (OpenAI-compatible server, same
model, same MTP speculation, greedy) + a host-side, opencode-style agent loop in Python.

The agent loop uses the HOST build of the exact agent core agentd runs on the GPU (sandbox/csrc/libsbx_host.so:
tool-call parsing, capability policy, the opencode tools, the bash / PowerShell subsets, RESUME tokenization), so
the only difference from GCPU is WHERE things run: CPU host + vLLM server instead of the GPU OS. Calls that need a
real process go to the same bubblewrap jail (escalations answered exactly like agentd_host.jail_worker does).

  --bash-jail   variant: every bash call runs in the real jail (pure opencode behaviour: one process per call); the
                other tools still run on the host agent core.

Prompts, chat template, system prompt, tools spec, max_new, context limit, turn limit (offline profile: 40) and
subagent handling mirror agentd (sandbox/csrc/agentd.cu).

usage:
  # the server (GPU 3):
  CUDA_VISIBLE_DEVICES=3 VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve MODEL --tokenizer MODEL/tokenizer-compat \
      --dtype bfloat16 --max-model-len 32768 --gpu-memory-utilization 0.80 --limit-mm-per-prompt '{"image":0,"video":0}' \
      --speculative-config '{"method":"mtp","num_speculative_tokens":3}' --enable-prefix-caching --max-num-seqs 16 \
      --host 127.0.0.1 --port 8391 --seed 0 --served-model-name qwen4
  python bench/agentic/run_baseline.py --url http://127.0.0.1:8391 --tag base_r1 [--only 01,02]
"""
import argparse
import base64
import ctypes
import json
import os
import queue
import re
import resource
import sys
import threading
import time
import urllib.request

import common
import agentd_host

L_HOST = os.path.join(common.SBX, "csrc", "libsbx_host.so")
Q4_ENDOFTEXT, Q4_IM_START, Q4_IM_END, Q4_THINK, Q4_THINK_END = 248044, 248045, 248046, 248068, 248069
AG_DONE, AG_ESCALATE, AG_FINAL, AG_SPAWN = 0, 1, 2, 3
PLACE = agentd_host.PLACE
VERDICT = agentd_host.VERDICT
TOOL_NAMES = agentd_host.TOOL_NAMES
CUT_MSG = "Error: your reply reached the per-turn output limit"
MAX_PROMPT = 32767            # the engine's record limit (agentd truncates longer RESUME records)


class Host:
    """The host build of the agent core. Calls are serialized (the library keeps a few process-wide scratch
    buffers); model calls and jail runs happen outside the lock."""

    def __init__(self):
        self.L = L = ctypes.CDLL(L_HOST)
        sbxt = os.path.join(common.SBX, "data", "qwen4.sbxt")
        assert L.sbx_agent_tok_load(sbxt.encode()) == 0
        L.sbx_agent_new.restype = ctypes.c_void_p
        self.lock = threading.Lock()
        self.cpu_s = 0.0              # thread CPU spent inside the agent core (tools, shell, parse, RESUME encode)

    def _t(self):
        return time.thread_time()

    def new(self, profile):
        with self.lock:
            return ctypes.c_void_p(self.L.sbx_agent_new((ctypes.c_uint32 * 10)(*agentd_host.PROFILES[profile]),
                                                        agentd_host.DEFAULT_ALLOW.encode()))

    def put(self, h, path, data):
        pb = path.encode("utf-8", "surrogateescape") if isinstance(path, str) else path
        with self.lock:
            return self.L.sbx_agent_put(h, pb, len(pb), data, len(data))

    def unlink(self, h, path):
        pb = path.encode("utf-8", "surrogateescape") if isinstance(path, str) else path
        with self.lock:
            return self.L.sbx_agent_unlink(h, pb, len(pb))

    def files(self, h, workspace_only=True):
        """Live files: {path: bytes}. workspace_only: the /workspace image agentd sends to the jail and exports
        (relative paths); else every file, with /tmp and /skills paths spelled absolutely."""
        out = {}
        with self.lock:
            for i in range(self.L.sbx_agent_nino(h)):
                pp, np_, dp, dn, fl = ctypes.c_void_p(), ctypes.c_uint32(), ctypes.c_void_p(), ctypes.c_uint32(), ctypes.c_uint32()
                self.L.sbx_agent_ino(h, i, ctypes.byref(pp), ctypes.byref(np_), ctypes.byref(dp), ctypes.byref(dn), ctypes.byref(fl))
                if fl.value & 6 or not fl.value & 1:
                    continue
                path = ctypes.string_at(pp, np_.value)
                if path[:1] and path[0] < 8:
                    if workspace_only:
                        continue
                    path = b"/" + path[1:]
                out[path.decode("utf-8", "surrogateescape")] = ctypes.string_at(dp, dn.value) if dn.value else b""
        return out

    def begin(self, h, ids):
        arr = (ctypes.c_int32 * len(ids))(*ids)
        with self.lock:
            t0 = self._t()
            n = self.L.sbx_agent_begin_turn(h, arr, len(ids))
            self.cpu_s += self._t() - t0
        return n

    def run(self, h):
        with self.lock:
            t0 = self._t()
            st = self.L.sbx_agent_run(h)
            self.cpu_s += self._t() - t0
        return st

    def done(self, h, out, ex):
        with self.lock:
            t0 = self._t()
            st = self.L.sbx_agent_done(h, out, len(out), ex)
            self.cpu_s += self._t() - t0
        return st

    def pending(self, h):
        cmd, n, pl = ctypes.c_void_p(), ctypes.c_uint32(), ctypes.c_int()
        with self.lock:
            tool = self.L.sbx_agent_pending(h, ctypes.byref(cmd), ctypes.byref(n), ctypes.byref(pl))
            c = ctypes.string_at(cmd, n.value).decode("utf-8", "replace") if n.value else ""
        return tool, c, pl.value

    def call_info(self, h, k, with_out=True):
        fn, nfn = ctypes.c_void_p(), ctypes.c_uint32()
        pl, vd, ex = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        rp, rn = ctypes.c_void_p(), ctypes.c_uint32()
        with self.lock:
            self.L.sbx_agent_call_info(h, k, ctypes.byref(fn), ctypes.byref(nfn), ctypes.byref(pl), ctypes.byref(vd),
                                       ctypes.byref(ex), ctypes.byref(rp), ctypes.byref(rn))
            return dict(tool=ctypes.string_at(fn, nfn.value).decode("utf-8", "replace") if nfn.value else None,
                        place=PLACE.get(pl.value, pl.value), verdict=VERDICT.get(vd.value, vd.value), exit=ex.value,
                        out=ctypes.string_at(rp, min(rn.value, 300)).decode("utf-8", "replace")
                        if with_out and 0 < rn.value < (1 << 28) else "")

    def params(self, h, k):
        out = {}
        with self.lock:
            j = 0
            while True:
                pn, pnn, pv, pnv = ctypes.c_void_p(), ctypes.c_uint32(), ctypes.c_void_p(), ctypes.c_uint32()
                if self.L.sbx_agent_param(h, k, j, ctypes.byref(pn), ctypes.byref(pnn), ctypes.byref(pv), ctypes.byref(pnv)) < 0:
                    break
                out[ctypes.string_at(pn, pnn.value).decode()] = ctypes.string_at(pv, pnv.value) if pnv.value else b""
                j += 1
        return out

    def resume(self, h):
        buf = (ctypes.c_int32 * 400000)()
        with self.lock:
            t0 = self._t()
            n = self.L.sbx_agent_resume_ids(h, 0, buf, 400000)
            self.cpu_s += self._t() - t0
        return list(buf[:max(n, 0)])

    def stats(self, h):
        o = (ctypes.c_uint32 * 8)()
        with self.lock:
            self.L.sbx_agent_stats(h, o)
        return dict(zip(["turns", "calls", "gpu", "jail", "net", "denied", "invalid"], list(o)[:7]))


class LLM:
    def __init__(self, url):
        self.url = url.rstrip("/") + "/v1/completions"

    def complete(self, ids, max_tokens):
        body = dict(model="qwen4", prompt=ids, max_tokens=max_tokens, temperature=0, top_p=1, top_k=-1,
                    stop_token_ids=[Q4_IM_END, Q4_ENDOFTEXT], skip_special_tokens=False, return_token_ids=True)
        for attempt in range(5):
            try:
                req = urllib.request.Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
                r = json.load(urllib.request.urlopen(req, timeout=1800))
                c = r["choices"][0]
                return c["token_ids"], c["finish_reason"]
            except Exception as ex:  # noqa: BLE001
                if attempt == 4:
                    raise
                print(json.dumps(dict(event="llm_retry", err=str(ex)[:300])), flush=True)
                time.sleep(5)


class Runner:
    def __init__(self, a, tok, host, llm):
        self.a, self.tok, self.host, self.llm = a, tok, host, llm
        import jail
        self.jail = jail.Jail(limits=dict(wall_s=120, cpu_s=120, disk="1g"))   # = agentd_host.jail_worker's offline jail
        self.jlock = threading.Lock()
        self.jail_log = open(os.path.join(common.RESULTS, a.tag + "_jail.jsonl"), "w")
        self.sub_lock = threading.Lock()
        self.subs_running = 0
        self.tasks_running = 0

    def enc(self, text):
        return self.tok(text, add_special_tokens=False, split_special_tokens=True)["input_ids"]

    # ---- the jail, exactly as agentd_host.jail_worker answers an escalation
    def jail_call(self, h, task, cmd, rec):
        files = self.host.files(h)
        t0 = time.time()
        res = self.jail.run("exec 2>&1; cd /workspace; " + cmd, files=files, shell="/bin/bash")
        outb = res["out"].encode("utf-8", "replace")
        if res["killed"]:
            outb += b"\n(command timed out)"
        for path, d in res["changed"].items():
            self.host.put(h, path, d)
        for path in res["deleted"]:
            self.host.unlink(h, path)
        rec["jail_s"] += time.time() - t0
        with self.jlock:
            self.jail_log.write(json.dumps(dict(t=time.time(), task=task, cmd=cmd[:300], exit=res["exit"],
                                                wall=round(time.time() - t0, 3), changed=len(res["changed"]),
                                                deleted=len(res["deleted"]), files_in=len(files))) + "\n")
            self.jail_log.flush()
        return outb, res["exit"] if res["exit"] is not None else -1

    # ---- one agent (a task, or a subagent) until its final answer / limit / context full
    def agent_loop(self, h, ctx, rec, task_id, prefix, depth, nchild):
        a = self.a
        turn_limit = agentd_host.PROFILES[common.PROFILE][9] or 50
        while True:
            if len(ctx) >= common.MAX_MODEL_LEN:          # the engine rejects the record: the task is stopped
                rec["errors"].append("Error: the engine rejected the next turn (the context is full); the task was stopped.")
                return None, "context_full"
            mt = min(a.max_new, common.MAX_MODEL_LEN - len(ctx))
            t0 = time.time()
            gen, fin = self.llm.complete(ctx, mt)
            rec["llm_s"] += time.time() - t0
            rec["gen_tokens" if depth == 0 else "sub_gen_tokens"] += len(gen)
            ctx = ctx + gen
            if fin == "length" and depth == 0:
                rec["cutoffs"] += 1
            nc = self.host.begin(h, gen)
            st0 = self.host.stats(h)
            text = self.tok.decode([x for x in gen if x not in (Q4_IM_END, Q4_ENDOFTEXT)], skip_special_tokens=False)
            if depth == 0:
                rec["turns"].append(round(time.time() - rec["t0"], 2))
                rec.setdefault("turn_text", []).append(text[:6000])
            if nc == 0 or st0["turns"] > turn_limit:
                if depth == 0:
                    rec["final"] = text[-800:]
                return text, "final"
            # the j-th spawn of a turn is its j-th task call that has a prompt (calls run in order)
            names = [self.host.call_info(h, k, with_out=False)["tool"] for k in range(nc)]
            task_calls = [k for k in range(nc) if names[k] == "task" and "prompt" in self.host.params(h, k)]
            spawn_i = 0
            st = self.host.run(h)
            while st in (AG_ESCALATE, AG_SPAWN):
                if st == AG_ESCALATE:
                    tool, cmd, place = self.host.pending(h)
                    rec["escalations"].append(dict(turn=st0["turns"], place=PLACE.get(place, place), cmd=cmd[:300], depth=depth))
                    out, ex = self.jail_call(h, task_id, cmd, rec)
                    st = self.host.done(h, out, ex)
                else:
                    k = task_calls[spawn_i] if spawn_i < len(task_calls) else None
                    spawn_i += 1
                    prompt = self.host.params(h, k).get("prompt", b"").decode("utf-8", "replace") if k is not None else ""
                    out, ex = self.subagent(h, rec, task_id, prefix, depth, nchild, prompt)
                    st = self.host.done(h, out, ex)
            infos = [self.host.call_info(h, k) for k in range(nc)]
            for k, c in enumerate(infos):
                c.update(turn=st0["turns"], call=k)
                (rec["calls"] if depth == 0 else rec["sub_calls"]).append(c)
            res = self.host.resume(h)
            if len(res) > MAX_PROMPT:
                res = res[:MAX_PROMPT]
            ctx = ctx + res

    def subagent(self, ph, rec, task_id, prefix, depth, nchild, prompt):
        """agentd's task tool: a child agent on the same workspace (the parent waits), prompt = the task's
        system+tools prefix + the subtask as a user turn; its final answer is the parent's result. A free slot is
        needed, as on GCPU: --agents slots minus running tasks minus running subagents."""
        if depth > 0:
            return b"Error: a subagent cannot start further subagents.", 1
        with self.sub_lock:
            ok = self.subs_running + self.tasks_running < self.a.agents and bool(prefix)
            if ok:
                self.subs_running += 1
        if not ok:
            return (b"Error: no free agent slot for a subagent right now; do the work directly." if prefix else
                    b"Error: subagents are not available for this task."), 1
        nchild[0] += 1
        child_no = nchild[0] - 1
        try:
            ch = self.host.new(common.PROFILE)
            for p, d in self.host.files(ph, workspace_only=False).items():
                self.host.put(ch, p if p.startswith("/") else "/workspace/" + p, d)
            ids = list(prefix) + [Q4_IM_START] + self.enc("user\n" + prompt) + [Q4_IM_END] + self.enc("\n") + \
                [Q4_IM_START] + self.enc("assistant\n") + [Q4_THINK, Q4_THINK_END]
            if len(ids) > MAX_PROMPT:
                ids = ids[:MAX_PROMPT]
            rec["subagents"] += 1
            text, how = self.agent_loop(ch, ids, rec, task_id, prefix, 1, [0])
            # shared workspace: the child's changes become the parent's
            before, after = self.host.files(ph, workspace_only=False), self.host.files(ch, workspace_only=False)
            for p, d in after.items():
                if before.get(p) != d:
                    self.host.put(ph, p if p.startswith("/") else "/workspace/" + p, d)
            for p in before:
                if p not in after:
                    self.host.unlink(ph, p if p.startswith("/") else "/workspace/" + p)
            if text is None:
                return b"Error: the subagent stopped (its context is full).", 1
            a0 = text.rfind("</think>")
            body = text[a0 + 8:] if a0 >= 0 else text
            body = body.lstrip("\n ")
            sid = (((task_id & 0x7FFFFFFFFFFFFF) << 8) | (child_no & 0xFF)) & 0xFFFFFFFFFFFF
            return ("<task id=\"agent_%d\" state=\"completed\">\n<task_result>\n%s\n</task_result>\n</task>" % (sid, body)).encode(), 0
        finally:
            with self.sub_lock:
                self.subs_running -= 1

    def run_task(self, t, task_id):
        ids, prefix_len = common.build_prompt(self.tok, t["prompt"])
        rec = dict(task=t["name"], prompt_tokens=len(ids), turns=[], calls=[], sub_calls=[], escalations=[], final=None,
                   errors=[], gen_tokens=0, sub_gen_tokens=0, cutoffs=0, llm_s=0.0, jail_s=0.0, subagents=0, t0=time.time())
        h = self.host.new(common.PROFILE)
        for p, d in t["repo"].items():
            self.host.put(h, "/workspace/" + p, d)
        with self.sub_lock:
            self.tasks_running += 1
        try:
            text, how = self.agent_loop(h, ids, rec, task_id, ids[:prefix_len], 0, [0])
        finally:
            with self.sub_lock:
                self.tasks_running -= 1
        rec["stats"] = self.host.stats(h)
        rec["end"] = how if isinstance(how, str) else "final"
        rec["wall_s"] = round(time.time() - rec["t0"], 1)
        rec["workspace"] = self.host.files(h)
        return rec


def find_server_pid(port):
    for x in os.listdir("/proc"):
        if not x.isdigit():
            continue
        try:
            c = open("/proc/%s/cmdline" % x, "rb").read().split(b"\0")
        except OSError:
            continue
        if b"serve" in c and b"--port" in c and str(port).encode() in c and any(b"vllm" in y for y in c[:3]):
            if os.path.basename(c[0]).startswith(b"python"):
                return int(x)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8391")
    ap.add_argument("--tag", default="base_r1")
    ap.add_argument("--only", default=None)
    ap.add_argument("--workers", type=int, default=8, help="tasks running at once (= GCPU's in-flight cap)")
    ap.add_argument("--agents", type=int, default=10, help="slots incl. subagents (as on GCPU)")
    ap.add_argument("--max-new", type=int, default=common.MAX_NEW)
    ap.add_argument("--bash-jail", action="store_true", help="variant: every bash call runs in the real jail")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    os.makedirs(common.RESULTS, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(os.path.join(common.MODEL, "tokenizer-compat"))
    host = Host()
    llm = LLM(a.url)
    if a.bash_jail:
        import baseline_bashjail
        R = baseline_bashjail.BashJailRunner(a, tok, host, llm)
    else:
        R = Runner(a, tok, host, llm)
    names = common.task_names(a.only)
    tasks = [common.load_task(n) for n in names]
    port = int(a.url.rsplit(":", 1)[1].split("/")[0])
    spid = find_server_pid(port)
    srv0 = common.cpu_s_tree(spid) if spid else None
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    rc0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.time()
    q = queue.Queue()
    for t in tasks:
        q.put(t)
    results, errs = {}, []

    def worker():
        while True:
            try:
                t = q.get_nowait()
            except queue.Empty:
                return
            try:
                r = R.run_task(t, 100 + int(t["name"].split("_")[0]))
                results[t["name"]] = r
                print(json.dumps(dict(task=t["name"], wall_s=r["wall_s"], end=r["end"], gen_tokens=r["gen_tokens"],
                                      errors=len(r["errors"]), **r["stats"])), flush=True)
            except Exception as ex:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                errs.append((t["name"], repr(ex)))

    ths = [threading.Thread(target=worker) for _ in range(a.workers)]
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    run_wall = time.time() - t0
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    rc1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    srv1 = common.cpu_s_tree(spid) if spid else None
    out_tasks, final_ws = {}, {}
    for t in tasks:
        r = results.get(t["name"])
        if r is None:
            out_tasks[t["name"]] = dict(task=t["name"], done=False, passed=False, error=[e for n, e in errs if n == t["name"]])
            continue
        ws = r.pop("workspace")
        final_ws[t["name"]] = dict(files={k: base64.b64encode(v).decode() for k, v in ws.items()
                                          if t["repo"].get(k) != v and "__pycache__" not in k},
                                   deleted=sorted(k for k in t["repo"] if k not in ws))
        g = common.grade(t, ws)
        changed = sorted(p for p, d in ws.items() if t["repo"].get(p) != d)
        deleted = sorted(p for p in t["repo"] if p not in ws)
        r.update(done=True, passed=g["passed"], grade_exit=g["exit"], grade_out=g["out"][-1500:], changed_files=changed,
                 deleted_files=deleted,
                 placements={k: sum(1 for c in r["calls"] if c["place"] == k) for k in ("GPU", "JAIL", "NET", "HOSTFS", "DEVICE", "INVALID")},
                 denied=sum(1 for c in r["calls"] if c["verdict"] != "allow"))
        r["llm_s"], r["jail_s"] = round(r["llm_s"], 1), round(r["jail_s"], 1)
        r.pop("t0")
        out_tasks[t["name"]] = r
        print("%-32s %s turns=%s calls=%s wall=%s" % (t["name"], "PASS" if g["passed"] else "FAIL", r["stats"]["turns"],
                                                     r["stats"]["calls"], r["wall_s"]), flush=True)
    summary = dict(stack="baseline-bashjail" if a.bash_jail else "baseline", tag=a.tag, url=a.url, tasks=len(tasks),
                   done=sum(1 for v in out_tasks.values() if v.get("done")),
                   passed=sum(1 for v in out_tasks.values() if v.get("passed")), run_wall_s=round(run_wall, 1),
                   workers=a.workers, max_new=a.max_new, profile=common.PROFILE,
                   server_pid=spid, server_cpu_s=round(srv1 - srv0, 2) if spid else None,
                   driver_cpu_s=round(ru1.ru_utime + ru1.ru_stime - ru0.ru_utime - ru0.ru_stime, 2),
                   jail_children_cpu_s=round(rc1.ru_utime + rc1.ru_stime - rc0.ru_utime - rc0.ru_stime, 2),
                   agent_core_thread_cpu_s=round(host.cpu_s, 2),
                   gen_tokens=sum(v.get("gen_tokens", 0) for v in out_tasks.values()),
                   placements={k: sum(v.get("placements", {}).get(k, 0) for v in out_tasks.values())
                               for k in ("GPU", "JAIL", "NET", "HOSTFS", "DEVICE", "INVALID")},
                   errors=errs)
    print(json.dumps(summary), flush=True)
    json.dump(dict(summary=summary, tasks=out_tasks), open(os.path.join(common.RESULTS, a.tag + ".json"), "w"), indent=1,
              default=str)
    json.dump(final_ws, open(os.path.join(common.RESULTS, a.tag + "_final_ws.json"), "w"))     # changed files (base64)


if __name__ == "__main__":
    main()
