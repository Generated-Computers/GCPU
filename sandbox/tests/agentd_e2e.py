"""End-to-end: Qwen4 on the gcpu engine with agentd (GPU agent runtime), tasks taken from opencode traces.

  1. boot the engine with --agentd N on one GPU, then SIGSTOP the boot process: from here on no host code of the
     engine *or* of the agent runtime runs (model, scheduler, tool-call parsing, policy, GPU tools, tokenization
     and RESUME all happen in GPU kernels)
  2. start the host jail worker (answers only the calls that need a real process / the network)
  3. submit tasks: the user prompts of recorded opencode sessions, with the workspace files those sessions saw
     (reconstructed from complete reads in the traces)
  4. collect the event stream; report turns, tool calls by placement, verdicts, timing and host CPU used.
usage: venv-vllm032/bin/python agentd_e2e.py --model FP8_VIEW --gpu 6 [--tasks 6] [--profile offline]
"""
import argparse
import json
import os
import re
import resource
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SBX = os.path.dirname(HERE)
CORE = os.path.join(os.path.dirname(SBX), "core")
sys.path.insert(0, os.path.join(SBX, "py"))
sys.path.insert(0, os.path.join(CORE, "tests"))
sys.path.insert(0, CORE)
import agentd_host  # noqa: E402
import tools_spec  # noqa: E402
from tools_replay import reconstruct  # noqa: E402


def trace_tasks(path, n, max_ws_bytes=2 << 20):
    """(prompt, files) from opencode sessions: files = complete reads seen anywhere in the same run directory."""
    runs = {}
    sessions = []
    for line in open(path):
        s = json.loads(line)
        if s["src"] != "opencode" or not s["messages"]:
            continue
        cwd = (s.get("cwd") or "").rstrip("/")
        files = runs.setdefault(cwd, {})
        for c in s["calls"]:
            if c["tool"] == "read" and c["status"] == "ok" and c["args"].get("path", "").startswith(cwd + "/"):
                txt = reconstruct(c["output"] or "")
                if txt is not None:
                    files.setdefault(c["args"]["path"][len(cwd) + 1:], txt.encode())
        user = next((m["content"] for m in s["messages"] if m["role"] == "user" and m.get("content")), None)
        if user:
            sessions.append((s["session"], cwd, user.strip().strip('"')))
    out, seen = [], set()
    for sid, cwd, user in sessions:
        key = user[:80]
        if key in seen or len(user) > 4000:
            continue
        seen.add(key)
        files, tot = {}, 0
        for p, d in sorted(runs.get(cwd, {}).items()):
            if tot + len(d) > max_ws_bytes:
                break
            files[p] = d
            tot += len(d)
        out.append((sid, user, files))
        if len(out) >= n:
            break
    return out


def cpu_s(pid):
    try:
        f = open("/proc/%d/stat" % pid).read().rsplit(")", 1)[1].split()
        return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK"), f[0]
    except OSError:
        return None, "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--gpu", default="6")
    ap.add_argument("--tasks", type=int, default=6)
    ap.add_argument("--task-offset", type=int, default=0, help="skip this many trace tasks (to split tasks over GPUs)")
    ap.add_argument("--task-list", default=None, help="comma-separated trace task indices (overrides --tasks/--task-offset)")
    ap.add_argument("--agents", type=int, default=4)
    ap.add_argument("--profile", default="offline")
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--traces", default="./traces/norm/sessions.jsonl")
    ap.add_argument("--boot-extra", default="--spec-mtp 3")
    ap.add_argument("--tag", default="agentd_e2e")
    ap.add_argument("--attach", action="store_true", help="use an engine (+agentd) already booted with this tag")
    ap.add_argument("--repeat", type=int, default=1, help="submit the task list this many times (scale tests)")
    ap.add_argument("--slots", type=int, default=0, help="engine slots (default: --agents)")
    ap.add_argument("--decode-buckets", default="1,2,4")
    ap.add_argument("--gpu-mem", default="0.80")
    a = ap.parse_args()
    from smoke import boot
    from transformers import AutoTokenizer
    logdir = os.path.join(SBX, "results")
    tok = AutoTokenizer.from_pretrained(os.path.join(a.model, "tokenizer-compat"))
    if a.task_list:
        idx = [int(x) for x in a.task_list.split(",")]
        alltasks = trace_tasks(a.traces, max(idx) + 1)
        tasks = [alltasks[i] for i in idx]
        task_ids = [1000 + i for i in idx]
    else:
        tasks = trace_tasks(a.traces, a.task_offset + a.tasks)[a.task_offset:]
        task_ids = [1000 + a.task_offset + i for i in range(len(tasks))]
    if a.repeat > 1:
        tasks = [t for r in range(a.repeat) for t in tasks]
        task_ids = [tid + 100000 * r for r in range(a.repeat) for tid in task_ids]
    shm = "gcpu_" + a.tag
    agd = shm + "-agentd"
    if a.attach:
        class _P:
            pass
        p = _P()
        p.pid = next(int(x) for x in os.listdir("/proc") if x.isdigit() and
                     ("--shm\x00" + shm + "\x00").encode() in open("/proc/%s/cmdline" % x, "rb").read())
        p.wait = lambda timeout=None: None
        p.kill = lambda: os.kill(p.pid, signal.SIGKILL)
        print(json.dumps(dict(event="attached", pid=p.pid)), flush=True)
        os.kill(p.pid, signal.SIGSTOP)
    else:
        p, ready = boot(a.model, a.gpu, shm, ["--adapter", "vllm32", "--dtype", "bfloat16", "--slots", str(a.slots or a.agents),
                                              "--max-model-len", "32768", "--decode-buckets", a.decode_buckets, "--gpu-mem", a.gpu_mem,
                                              "--agentd", str(a.agents)] + a.boot_extra.split(),
                        os.path.join(logdir, a.tag + "_boot.log"))
        print(json.dumps(dict(event="ready", agentd=ready.get("agentd"), kv_gib=ready.get("kv_gib"), gpu_mem_gib=ready.get("gpu_mem_gib"))), flush=True)
        os.kill(p.pid, signal.SIGSTOP)                   # freeze the boot process: engine + agentd are GPU-only now
    boot_cpu0, _ = cpu_s(p.pid)
    wlog = os.path.join(logdir, a.tag + "_jail.jsonl")
    if os.path.exists(wlog):
        os.unlink(wlog)
    worker = subprocess.Popen([sys.executable, "-c", "import sys; sys.path.insert(0, %r); import agentd_host; agentd_host.jail_worker(%r, log=%r)"
                               % (os.path.join(SBX, "py"), agd, wlog)], env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    cl = agentd_host.Client(agd)
    t0 = time.time()
    rec = {}
    for i, (sid, user, files) in enumerate(tasks):
        msgs = [{"role": "system", "content": tools_spec.SYSTEM}, {"role": "user", "content": user}]
        ids = tok.apply_chat_template(msgs, tools=tools_spec.TOOLS, tokenize=True, add_generation_prompt=True,
                                      enable_thinking=False)
        if hasattr(ids, "keys"):              # BatchEncoding
            ids = ids["input_ids"]
        pre = tok.apply_chat_template(msgs[:1], tools=tools_spec.TOOLS, tokenize=True, add_generation_prompt=False,
                                      enable_thinking=False)
        if hasattr(pre, "keys"):
            pre = pre["input_ids"]
        prefix_len = len(pre) if list(ids[:len(pre)]) == list(pre) else 0
        tid = task_ids[i]
        rec[tid] = dict(session=sid, prompt=user[:200], files=len(files), prompt_tokens=len(ids), t_submit=time.time(),
                        turns=[], calls=[], final=None, stats=None)
        cl.submit(tid, list(ids), files, profile=a.profile, max_new=a.max_new, prefix_len=prefix_len)
    pending = set(rec)
    transcript = open(os.path.join(logdir, a.tag + "_events.jsonl"), "w")
    while pending and time.time() - t0 < a.timeout:
        evs = cl.events()
        if not evs:
            time.sleep(0.05)
            continue
        for e in evs:
            r = rec.get(e["task"])
            if r is None:
                continue
            pl = e["payload"]
            transcript.write(json.dumps(dict(e, payload=pl.decode("utf-8", "replace")[:4000], t=round(time.time() - t0, 3))) + "\n")
            if e.get("sub") is not None:          # a subagent's own events: count them under the parent
                r.setdefault("sub_events", 0)
                r["sub_events"] += 1
                if e["kind"] == "RESULT":
                    r["calls"].append(dict(turn=e["turn"], call=e["call"], place=e["place"], verdict=e["verdict"], exit=e["exit"], sub=True,
                                           out=pl[:200].decode("utf-8", "replace")))
                continue
            if e["kind"] == "RESULT":
                r["calls"].append(dict(turn=e["turn"], call=e["call"], place=e["place"], verdict=e["verdict"], exit=e["exit"],
                                       out=pl[:200].decode("utf-8", "replace")))
            elif e["kind"] in ("TURN", "FINAL"):
                r["turns"].append(round(time.time() - r["t_submit"], 2))
                if e["kind"] == "FINAL":
                    r["final"] = pl.decode("utf-8", "replace")[-600:]
            elif e["kind"] == "STATS":
                import struct
                st = struct.unpack("<8I", pl[:32])
                r["stats"] = dict(zip(["turns", "calls", "gpu", "jail", "net", "denied", "invalid"], st[:7]))
                r["wall_s"] = round(time.time() - r["t_submit"], 1)
                pending.discard(e["task"])
                print(json.dumps(dict(task=e["task"], prompt=r["prompt"][:90], files=r["files"], wall_s=r["wall_s"], **r["stats"])), flush=True)
    transcript.close()
    boot_cpu1, boot_state = cpu_s(p.pid)
    wcpu, _ = cpu_s(worker.pid)
    agst = cl.r.stats()
    summary = dict(event="summary", tasks=len(rec), done=len(rec) - len(pending), wall_s=round(time.time() - t0, 1),
                   boot_cpu_s_while_frozen=round((boot_cpu1 or 0) - (boot_cpu0 or 0), 3), boot_state=boot_state,
                   jail_worker_cpu_s=wcpu, agentd=agst,
                   placements={k: sum(1 for r in rec.values() for c in r["calls"] if c["place"] == k)
                               for k in ("GPU", "JAIL", "NET", "HOSTFS", "DEVICE", "INVALID")},
                   denied=sum(1 for r in rec.values() for c in r["calls"] if c["verdict"] != "allow"))
    print(json.dumps(summary), flush=True)
    json.dump(dict(summary=summary, tasks=rec), open(os.path.join(logdir, a.tag + ".json"), "w"), indent=1, default=str)
    # shut down: agentd, then the engine
    cl.r.stop()
    worker.terminate()
    os.kill(p.pid, signal.SIGCONT)
    time.sleep(1)
    from gcpu_core import abi
    try:
        c = abi.Client(shm, wait_s=10)
        c.stop_engine(); c.close()
    except Exception as ex:  # noqa: BLE001
        print("engine stop:", ex)
    try:
        if hasattr(p, "poll"):
            p.wait(timeout=60)
        else:
            for _ in range(60):
                if not os.path.exists("/proc/%d" % p.pid):
                    break
                time.sleep(1)
            else:
                p.kill()
    except subprocess.TimeoutExpired:
        p.kill()


if __name__ == "__main__":
    main()
