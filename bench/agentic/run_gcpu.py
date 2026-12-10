"""GCPU harness of the agentic correctness benchmark.

  1. boot Qwen4-35B-A3B FP8 on the GCPU engine with agentd (same boot args as sandbox/tests/agentd_e2e.py, more
     agent slots), then SIGSTOP the boot process: model, scheduling, tool-call parsing, policy, GPU tools,
     tokenization and RESUME all run on the GPU from here on
  2. start the host jail worker (answers only the calls that need a real process)
  3. submit the tasks (at most --inflight at a time; the remaining agent slots serve `task` subagents)
  4. per task, collect events until STATS; FINAL is followed by the workspace export (FILE / DELETED / WSDONE),
     from which the final workspace is rebuilt
  5. grade every final workspace with the task's hidden test.sh in the host jail (after the run, so grading is
     not counted as stack CPU)

usage: python bench/agentic/run_gcpu.py --gpu 2 --tag gcpu_r1 [--only 01,02] [--attach]
"""
import argparse
import base64
import json
import os
import re
import resource
import signal
import struct
import subprocess
import sys
import time

import common

sys.path.insert(0, os.path.join(common.GCPU, "core", "tests"))
sys.path.insert(0, os.path.join(common.GCPU, "core"))
import agentd_host  # noqa: E402

CUT_MSG = "Error: your reply reached the per-turn output limit"


def boot_engine(a, logdir):
    from smoke import boot
    shm = "gcpu_bench_" + a.tag
    extra = ["--adapter", "vllm32", "--dtype", "bfloat16", "--slots", str(a.agents), "--max-model-len",
             str(common.MAX_MODEL_LEN), "--decode-buckets", a.decode_buckets, "--gpu-mem", "0.80",
             "--agentd", str(a.agents)] + (["--agentd-gpu-only"] if a.gpu_only else []) + \
        (["--agentd-python", a.python] if a.python else []) + (["--agentd-py-cubin", a.py_cubin] if a.py_cubin else []) + \
        a.boot_extra.split()
    t0 = time.time()
    for attempt in range(2):          # the stable agentd library may be replaced during the night: retry once
        try:
            p, ready = boot(common.MODEL, a.gpu, shm, extra, os.path.join(logdir, a.tag + "_boot.log"))
            break
        except RuntimeError as ex:
            print(json.dumps(dict(event="boot_failed", attempt=attempt, err=str(ex)[-600:])), flush=True)
            if attempt == 1:
                raise
            time.sleep(10)
    print(json.dumps(dict(event="ready", pid=p.pid, boot_s=round(time.time() - t0, 1), agentd=ready.get("agentd"),
                          kv_gib=ready.get("kv_gib"), gpu_mem_gib=ready.get("gpu_mem_gib"), boot_args=extra)), flush=True)
    return p, shm, ready, extra


def attach_engine(tag):
    shm = "gcpu_bench_" + tag

    class _P:
        pass
    p = _P()
    p.pid = next(int(x) for x in os.listdir("/proc") if x.isdigit() and os.path.exists("/proc/%s/cmdline" % x) and
                 ("--shm\x00" + shm + "\x00").encode() in open("/proc/%s/cmdline" % x, "rb").read())
    p.poll = lambda: None
    return p, shm


def shutdown(p, shm, cl, worker):
    try:
        cl.r.stop()
    except Exception:  # noqa: BLE001
        pass
    if worker is not None:
        worker.terminate()
        try:
            worker.wait(timeout=10)
        except subprocess.TimeoutExpired:
            worker.kill()
    os.kill(p.pid, signal.SIGCONT)
    time.sleep(1)
    from gcpu_core import abi
    try:
        c = abi.Client(shm, wait_s=10)
        c.stop_engine()
        c.close()
    except Exception as ex:  # noqa: BLE001
        print("engine stop:", ex)
    for _ in range(90):
        if not os.path.exists("/proc/%d" % p.pid) or open("/proc/%d/stat" % p.pid).read().rsplit(")", 1)[1].split()[0] == "Z":
            break
        time.sleep(1)
    else:
        os.kill(p.pid, signal.SIGKILL)
    if hasattr(p, "wait"):
        try:
            p.wait(timeout=10)
        except Exception:  # noqa: BLE001
            pass
    for f in (shm, shm + "-agentd"):
        try:
            os.unlink("/dev/shm/" + f)
        except OSError:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="2")
    ap.add_argument("--tag", default="gcpu_r1")
    ap.add_argument("--only", default=None, help="task numbers/names, comma-separated")
    ap.add_argument("--agents", type=int, default=10, help="agentd slots (= engine slots)")
    ap.add_argument("--inflight", type=int, default=8, help="top-level tasks running at once")
    ap.add_argument("--decode-buckets", default="1,2,4,8")
    ap.add_argument("--boot-extra", default="--spec-mtp 3")
    ap.add_argument("--max-new", type=int, default=common.MAX_NEW)
    ap.add_argument("--timeout", type=float, default=4 * 3600, help="whole run")
    ap.add_argument("--attach", action="store_true", help="use an engine already booted with this tag")
    ap.add_argument("--keep", action="store_true", help="leave the engine running (frozen) at the end")
    ap.add_argument("--jail-worker", default="stock", choices=["stock", "par"],
                    help="stock: agentd_host.jail_worker (serial); par: jail_worker_par.py (concurrent)")
    ap.add_argument("--python", default=None, metavar="SNAP", help="python3 on the GPU (zygote snapshot)")
    ap.add_argument("--py-cubin", default=None, help="the pyvm JIT kernel")
    ap.add_argument("--gpu-only", action="store_true",
                    help="GPU-only system: boot with --agentd-gpu-only, profile gpu-only, no host jail worker (grading still "
                         "uses the host jail after the run)")
    a = ap.parse_args()
    profile = "gpu-only" if a.gpu_only else common.PROFILE
    from transformers import AutoTokenizer
    logdir = common.RESULTS
    os.makedirs(logdir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(os.path.join(common.MODEL, "tokenizer-compat"))
    names = common.task_names(a.only)
    tasks = [common.load_task(n) for n in names]
    boot_args = None
    if a.attach:
        p, shm = attach_engine(a.tag)
        os.kill(p.pid, signal.SIGSTOP)
    else:
        p, shm, ready, boot_args = boot_engine(a, logdir)
        os.kill(p.pid, signal.SIGSTOP)              # freeze: engine + agentd are GPU-only from here on
    with open(os.path.join(logdir, ".pids"), "a") as f:
        f.write("gcpu_boot=%d tag=%s gpu=%s shm=%s\n" % (p.pid, a.tag, a.gpu, shm))
    agd = shm + "-agentd"
    boot_cpu0, _ = common.cpu_s(p.pid)
    wlog = os.path.join(logdir, a.tag + "_jail.jsonl")
    if os.path.exists(wlog):
        os.unlink(wlog)
    if a.jail_worker == "stock":          # sandbox/py/agentd_host.jail_worker: one jail call at a time
        wcmd = ("import sys; sys.path.insert(0, %r); import common; import agentd_host; "
                "agentd_host.jail_worker(%r, log=%r)" % (common.HERE, agd, wlog))
    else:                                 # bench/agentic/jail_worker_par.py: concurrent jail calls
        wcmd = ("import sys; sys.path.insert(0, %r); import jail_worker_par; jail_worker_par.run(%r, log=%r, threads=%d)"
                % (common.HERE, agd, wlog, a.agents))
    worker = None if a.gpu_only else subprocess.Popen([sys.executable, "-c", wcmd], env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    cl = agentd_host.Client(agd)
    # prompts (client work: tokenized here, like any client would)
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    t0 = time.time()
    rec, queue = {}, []
    for i, t in enumerate(tasks):
        ids, prefix_len = common.build_prompt(tok, t["prompt"])
        tid = 100 + int(t["name"].split("_")[0])
        rec[tid] = dict(task=t["name"], prompt_tokens=len(ids), turns=[], calls=[], sub_calls=[], final=None, stats=None,
                        errors=[], export=agentd_host.WorkspaceExport(), turn_text=[], t_submit=None)
        queue.append((tid, ids, prefix_len, t))
    pending, running = set(rec), set()
    transcript = open(os.path.join(logdir, a.tag + "_events.jsonl"), "w")
    while pending and time.time() - t0 < a.timeout:
        # submit while there is room (task ring and the in-flight cap)
        while queue and len(running) < a.inflight and cl.r.g64("task_tail") - cl.r.g64("task_head") < cl.r.ntask:
            tid, ids, prefix_len, t = queue.pop(0)
            rec[tid]["t_submit"] = time.time()
            cl.submit(tid, ids, t["repo"], profile=profile, max_new=a.max_new, prefix_len=prefix_len)
            running.add(tid)
        evs = cl.events()
        if not evs:
            transcript.flush()                    # (the transcript is how a live run is watched)
            time.sleep(0.05)
            continue
        for e in evs:
            r = rec.get(e["task"])
            if r is None:
                continue
            pl = e["payload"]
            if e["kind"] not in ("FILE",):
                transcript.write(json.dumps(dict(e, payload=pl.decode("utf-8", "replace")[:6000],
                                                 t=round(time.time() - t0, 3))) + "\n")
            if e.get("sub") is not None:          # a subagent's own events: kept apart, counted under the parent
                if e["kind"] == "RESULT":
                    r["sub_calls"].append(dict(sub=e["sub"], turn=e["turn"], call=e["call"], place=e["place"],
                                               verdict=e["verdict"], exit=e["exit"], out=pl[:300].decode("utf-8", "replace")))
                elif e["kind"] in ("TURN", "FINAL"):
                    r.setdefault("sub_turn_text", []).append(pl.decode("utf-8", "replace"))
                continue
            k = e["kind"]
            if k in ("FILE", "DELETED", "WSDONE"):
                r["export"].feed(e)
            elif k == "RESULT":
                r["calls"].append(dict(turn=e["turn"], call=e["call"], place=e["place"], verdict=e["verdict"], exit=e["exit"],
                                       out=pl[:300].decode("utf-8", "replace")))
            elif k in ("TURN", "FINAL"):
                r["turns"].append(round(time.time() - r["t_submit"], 2))
                r["turn_text"].append(pl.decode("utf-8", "replace"))
                if k == "FINAL":
                    r["final"] = pl.decode("utf-8", "replace")[-800:]
            elif k == "CALL":
                r.setdefault("escalations", []).append(dict(turn=e["turn"], call=e["call"], place=e["place"],
                                                            exit=e["exit"], cmd=pl[:300].decode("utf-8", "replace")))
            elif k == "ERROR":
                r["errors"].append(pl.decode("utf-8", "replace"))
            elif k == "STATS":
                st = struct.unpack("<8I", pl[:32])
                r["stats"] = dict(zip(["turns", "calls", "gpu", "jail", "net", "denied", "invalid", "spawn"], st))
                r["wall_s"] = round(time.time() - r["t_submit"], 1)
                r["t_done"] = round(time.time() - t0, 1)
                pending.discard(e["task"])
                running.discard(e["task"])
                print(json.dumps(dict(task=r["task"], wall_s=r["wall_s"], export=r["export"].summary, errors=len(r["errors"]),
                                      **r["stats"])), flush=True)
    transcript.close()
    run_wall = time.time() - t0
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    boot_cpu1, boot_state = common.cpu_s(p.pid)
    w_self, _ = common.cpu_s(worker.pid) if worker else (0.0, None)
    w_tree = common.cpu_s_tree(worker.pid) if worker else 0.0
    agst = cl.r.stats()
    if not a.keep:
        shutdown(p, shm, cl, worker)
        worker = None
    elif worker:
        worker.terminate()
    # ---- grade (after the run: not stack CPU) and summarize
    out_tasks, final_ws = {}, {}
    for tid, r in sorted(rec.items()):
        t = next(x for x in tasks if x["name"] == r["task"])
        ex = r.pop("export")
        done = r["stats"] is not None
        ws = common.final_workspace(t["repo"], ex.files, ex.deleted) if ex.done else None
        g = common.grade(t, ws) if ws is not None else dict(passed=False, exit=None, out="(no workspace export)")
        names_ = []
        for txt in r["turn_text"]:
            names_.append(re.findall(r"<function=([^>\n]+)>", txt))
        for c in r["calls"]:
            nm = names_[c["turn"] - 1] if 0 < c["turn"] <= len(names_) else []
            c["tool"] = nm[c["call"]] if c["call"] < len(nm) else None
        tlen = [len(tok(x, add_special_tokens=False)["input_ids"]) for x in r["turn_text"]]
        gen_tokens = sum(n + 1 for n in tlen)        # + the end-of-turn token
        cut_turns = {c["turn"] for c in r["calls"] if c["out"].startswith(CUT_MSG)} | \
            {i + 1 for i, n in enumerate(tlen) if n >= a.max_new - 1}
        cutoffs = len(cut_turns)
        sub_gen = sum(len(tok(x, add_special_tokens=False)["input_ids"]) + 1 for x in r.pop("sub_turn_text", []))
        r.update(done=done, passed=g["passed"], sub_gen_tokens_retok=sub_gen, grade_exit=g["exit"], grade_out=g["out"][-1500:],
                 export_summary=ex.summary, changed_files=sorted(ex.files), deleted_files=sorted(ex.deleted),
                 gen_tokens_retok=gen_tokens, cutoffs=cutoffs,
                 placements={k: sum(1 for c in r["calls"] if c["place"] == k) for k in ("GPU", "JAIL", "NET", "HOSTFS", "DEVICE", "INVALID")},
                 denied=sum(1 for c in r["calls"] if c["verdict"] != "allow"))
        r.pop("turn_text")
        final_ws[r["task"]] = dict(files={k: base64.b64encode(v).decode() for k, v in ex.files.items() if "__pycache__" not in k},
                                   deleted=sorted(ex.deleted))
        out_tasks[r["task"]] = r
        print("%-32s %s turns=%s calls=%s wall=%s" % (r["task"], "PASS" if g["passed"] else "FAIL",
                                                     (r["stats"] or {}).get("turns"), (r["stats"] or {}).get("calls"),
                                                     r.get("wall_s")), flush=True)
    summary = dict(stack="gcpu", tag=a.tag, gpu=a.gpu, tasks=len(rec), done=sum(v["done"] for v in out_tasks.values()),
                   passed=sum(v["passed"] for v in out_tasks.values()), run_wall_s=round(run_wall, 1),
                   boot_args=boot_args, jail_worker=a.jail_worker, agents=a.agents, inflight=a.inflight, max_new=a.max_new, profile=profile, gpu_only=a.gpu_only,
                   boot_cpu_s_while_frozen=round((boot_cpu1 or 0) - (boot_cpu0 or 0), 3), boot_state=boot_state,
                   jail_worker_cpu_s=w_self, jail_worker_cpu_s_with_jails=round(w_tree or 0, 2),
                   driver_cpu_s=round(ru1.ru_utime + ru1.ru_stime - ru0.ru_utime - ru0.ru_stime, 2), agentd=agst,
                   gen_tokens_retok=sum(v["gen_tokens_retok"] for v in out_tasks.values()),
                   placements={k: sum(v["placements"][k] for v in out_tasks.values()) for k in ("GPU", "JAIL", "NET", "HOSTFS", "DEVICE", "INVALID")},
                   jail_calls_logged=sum(1 for _ in open(wlog)) if os.path.exists(wlog) else 0)
    print(json.dumps(summary), flush=True)
    json.dump(dict(summary=summary, tasks=out_tasks), open(os.path.join(logdir, a.tag + ".json"), "w"), indent=1, default=str)
    json.dump(final_ws, open(os.path.join(logdir, a.tag + "_final_ws.json"), "w"))     # changed files (base64), for audit


if __name__ == "__main__":
    main()
