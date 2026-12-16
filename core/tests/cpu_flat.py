"""Step-4 acceptance: the server's CPU stays flat as load rises.

    python tests/cpu_flat.py --engine gcpu --model PATH --gpu 3 [--levels 1,4,16,64] [--duration 20]
    python tests/cpu_flat.py --engine vllm --model PATH --gpu 3          # baseline: vllm serve (OpenAI API)

Closed-loop text clients: each stream sends a chat request (shared system prompt + a unique ~250-word document +
an instruction), receives exactly --max-new tokens (EOS ignored, so both engines do the same work) as streamed
text, and immediately sends the next one. --procs client processes share the streams.

gcpu: the clients are remote-style. They apply the chat template, tokenize and detokenize themselves and reach
the engine only through gcpu-rdma (one-sided RDMA over the NIC; RoCE loopback when the clients run on the same
host). The boot process and gcpu-rdma are SIGSTOPped for the whole measurement, so the server's CPU time is
measured, not estimated. vLLM: `vllm serve` with the same model; clients send chat requests over HTTP (text in,
streamed text out: tokenization, chat template and detokenization run in the server, as deployed).

Per level: generated tokens/s, TTFT and ITL as the clients see them, CPU seconds of the server's processes and
of the clients, over the level's whole window (including the drain of requests in flight at its end).
"""
import argparse
import json
import multiprocessing as mp
import os
import random
import signal
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

SYSTEM = ("You are a careful technical assistant. Answer precisely, keep a neutral tone, prefer short sentences, "
          "and when a document is given, rely only on its content. If something is unclear, say what is missing. "
          "Use plain language that an engineer new to the topic can follow, define abbreviations on first use, and "
          "do not invent facts, numbers or names that are not in the document.")
WORDS = ("system kernel memory buffer latency throughput queue packet driver socket thread process scheduler "
         "allocation cache page device interrupt register pipeline batch token model layer weight gradient tensor "
         "network switch router link bandwidth storage volume replica shard index query transaction commit log "
         "cluster node rack power cooling sensor signal clock frequency voltage current circuit board chip core").split()


def messages(salt, k):
    r = random.Random(salt * 1_000_003 + k)
    doc = " ".join(r.choice(WORDS) for _ in range(250))
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Document {salt}-{k}: {doc}\n\nSummarize the document above in a few sentences."}]


def pct(xs, q):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))]


# ---- client workers (one process each, persistent across levels) -------------------------------------------
def gcpu_worker(conn, wid, endpoint, model, max_new):
    from gcpu_core.rdma import RdmaClient
    from gcpu_core.text import Detokenizer, load_tokenizer
    tok = load_tokenizer(model)
    c = RdmaClient.from_endpoint(endpoint)
    conn.send(("ready", c.lane))
    rid_base = (wid + 1) << 40
    nreq = 0
    while True:
        cmd = conn.recv()
        if cmd[0] == "quit":
            break
        _, nstreams, duration, salt = cmd
        cpu0 = time.process_time()
        t_start = time.perf_counter()
        t_end = t_start + duration
        live, out = {}, dict(ttft=[], itl=[], e2e=[], tokens_in_window=0, requests=0, chars=0)

        def start():
            nonlocal nreq
            nreq += 1
            rid = rid_base + nreq
            t0 = time.perf_counter()
            ids = tok.apply_chat_template(messages(salt, rid), add_generation_prompt=True, return_dict=False)   # client-side
            c.submit(rid, ids, max_new, eos=[])
            live[rid] = dict(t0=t0, last=None, n=0, det=Detokenizer(tok))

        for _ in range(nstreams):
            start()
        while live:
            recs = c.poll()
            now = time.perf_counter()
            for rid, idx, token, fl in recs:
                s = live.get(rid)
                if s is None:
                    continue
                if fl & 24:
                    raise RuntimeError(f"request {rid} failed: flags {fl}")
                out["chars"] += len(s["det"].push(token))           # client-side detokenization
                if s["last"] is None:
                    out["ttft"].append(now - s["t0"])
                else:
                    out["itl"].append(now - s["last"])
                s["last"] = now
                s["n"] += 1
                if now <= t_end:
                    out["tokens_in_window"] += 1
                if fl & 1:
                    out["e2e"].append(now - s["t0"])
                    out["requests"] += 1
                    del live[rid]
                    if now < t_end:
                        start()
            if not recs:
                time.sleep(0.0001)
        out["client_cpu_s"] = time.process_time() - cpu0
        out["wall_s"] = time.perf_counter() - t_start
        conn.send(("done", out))
    c.close()


def vllm_worker(conn, wid, url, model, max_new):
    import asyncio
    import aiohttp
    conn.send(("ready", None))

    async def level(nstreams, duration, salt):
        out = dict(ttft=[], itl=[], e2e=[], tokens_in_window=0, requests=0, chars=0)
        t_start = time.perf_counter()
        t_end = t_start + duration
        counter = [0]
        timeout = aiohttp.ClientTimeout(total=600)
        async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0)) as sess:
            async def stream():
                while True:
                    counter[0] += 1
                    k = (wid + 1) * 1_000_000 + counter[0]
                    body = dict(model=model, messages=messages(salt, k), max_tokens=max_new, ignore_eos=True,
                                temperature=0.0, stream=True, stream_options=dict(include_usage=True))
                    t0 = time.perf_counter()
                    last, n = None, 0
                    async with sess.post(url, json=body) as resp:
                        if resp.status != 200:
                            raise RuntimeError(f"HTTP {resp.status}: {await resp.text()}")
                        async for raw in resp.content:
                            line = raw.decode().strip()
                            if not line.startswith("data: ") or line == "data: [DONE]":
                                continue
                            ev = json.loads(line[6:])
                            if not ev.get("choices"):
                                continue
                            piece = ev["choices"][0].get("delta", {}).get("content") or ""
                            if not piece and last is not None:
                                continue
                            now = time.perf_counter()
                            if last is None:
                                out["ttft"].append(now - t0)
                            else:
                                out["itl"].append(now - last)
                            last = now
                            n += 1
                            out["chars"] += len(piece)
                            if now <= t_end:
                                out["tokens_in_window"] += 1
                    out["e2e"].append(time.perf_counter() - t0)
                    out["requests"] += 1
                    if time.perf_counter() >= t_end:
                        return
            await asyncio.gather(*[stream() for _ in range(nstreams)])
        return out

    while True:
        cmd = conn.recv()
        if cmd[0] == "quit":
            break
        _, nstreams, duration, salt = cmd
        cpu0 = time.process_time()
        t0 = time.perf_counter()
        out = asyncio.run(level(nstreams, duration, salt))
        out["client_cpu_s"] = time.process_time() - cpu0
        out["wall_s"] = time.perf_counter() - t0
        conn.send(("done", out))


# ---- server side ---------------------------------------------------------------------------------------------
def tree_cpu_s(pids):
    import psutil
    tot = 0.0
    for pid in pids:
        try:
            p = psutil.Process(pid)
            for q in [p] + p.children(recursive=True):
                try:
                    t = q.cpu_times()
                    tot += t.user + t.system
                except psutil.NoSuchProcess:
                    pass
        except psutil.NoSuchProcess:
            pass
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["gcpu", "vllm"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--gpu", default="3")
    ap.add_argument("--levels", default="1,4,16,64")
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--max-seqs", type=int, default=64)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--no-freeze", action="store_true")
    ap.add_argument("--port", type=int, default=18600, help="vllm serve port")
    ap.add_argument("--tag", default="llama")
    a = ap.parse_args()
    logdir = os.path.join(ROOT, "..", "logs", "step4")
    os.makedirs(logdir, exist_ok=True)
    levels = [int(x) for x in a.levels.split(",")]
    server_pids, procs, info = [], [], {}
    boot_p = rdma_p = vsrv = None
    try:
        if a.engine == "gcpu":
            from smoke import boot, start_rdma
            shm = f"gcpu_cpuflat_{a.tag}"
            dec = ",".join(str(b) for b in [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64] if b <= a.max_seqs)
            boot_p, ready = boot(a.model, a.gpu, shm, ["--slots", str(a.max_seqs), "--max-model-len", str(a.max_model_len),
                                                       "--decode-buckets", dec], os.path.join(logdir, f"cpuflat_{a.tag}_boot.log"))
            rdma_p, rready = start_rdma(shm, os.path.join(logdir, f"cpuflat_{a.tag}_rdma.log"), boot_p=boot_p)
            info = dict(boot=ready, rdma=rready)
            server_pids = [boot_p.pid, rdma_p.pid]
            target, args = gcpu_worker, (f"/dev/shm/{shm}.rdma", a.model, a.max_new)
        else:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu))
            log = open(os.path.join(logdir, f"cpuflat_{a.tag}_vllm_serve.log"), "w")
            vsrv = subprocess.Popen([os.path.join(os.path.dirname(sys.executable), "vllm"), "serve", a.model,
                                     "--port", str(a.port), "--host", "127.0.0.1", "--max-num-seqs", str(a.max_seqs),
                                     "--max-model-len", str(a.max_model_len), "--gpu-memory-utilization", "0.9",
                                     "--disable-uvicorn-access-log", "--served-model-name", "m"],
                                    env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            import urllib.request
            t0 = time.time()
            while True:
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{a.port}/v1/models", timeout=2).read()
                    break
                except Exception:
                    if vsrv.poll() is not None or time.time() - t0 > 1800:
                        raise RuntimeError("vllm serve did not come up (see its log)")
                    time.sleep(2)
            server_pids = [vsrv.pid]
            target, args = vllm_worker, (f"http://127.0.0.1:{a.port}/v1/chat/completions", "m", a.max_new)
        ctx = mp.get_context("spawn")
        for w in range(a.procs):
            pa, pb = ctx.Pipe()
            pr = ctx.Process(target=target, args=(pb, w) + args, daemon=True)
            pr.start()
            procs.append((pr, pa))
        lanes = [pa.recv()[1] for _, pa in procs]
        print(json.dumps(dict(event="clients_ready", lanes=lanes)), flush=True)

        def run_level(conc, duration, salt):
            share = [conc // a.procs + (1 if i < conc % a.procs else 0) for i in range(a.procs)]
            cpu0 = tree_cpu_s(server_pids)
            t0 = time.perf_counter()
            for (pr, pa), n in zip(procs, share):
                if n:
                    pa.send(("run", n, duration, salt))
            res = [pa.recv()[1] for (pr, pa), n in zip(procs, share) if n]
            wall = time.perf_counter() - t0
            cpu = tree_cpu_s(server_pids) - cpu0
            ttft = [x for r in res for x in r["ttft"]]
            itl = [x for r in res for x in r["itl"]]
            e2e = [x for r in res for x in r["e2e"]]
            return dict(concurrency=conc, duration_s=duration, window_s=round(wall, 2),
                        tokens_per_s=round(sum(r["tokens_in_window"] for r in res) / duration, 1),
                        requests=sum(r["requests"] for r in res),
                        ttft_ms=dict(p50=round(1e3 * pct(ttft, 0.5), 1), p95=round(1e3 * pct(ttft, 0.95), 1),
                                     mean=round(1e3 * statistics.mean(ttft), 1) if ttft else None),
                        itl_ms=dict(p50=round(1e3 * pct(itl, 0.5), 2), p95=round(1e3 * pct(itl, 0.95), 2),
                                    p99=round(1e3 * pct(itl, 0.99), 2)),
                        e2e_s_p50=round(pct(e2e, 0.5), 3),
                        server_cpu_s=round(cpu, 3), server_cpu_cores=round(cpu / wall, 4),
                        client_cpu_s=round(sum(r["client_cpu_s"] for r in res), 2),
                        chars=sum(r["chars"] for r in res))

        run_level(min(8, a.procs), 5.0, 999)                       # warmup (untimed)
        if a.engine == "gcpu" and not a.no_freeze:
            for pid in server_pids:
                os.kill(pid, signal.SIGSTOP)                      # from here on no server process can run
        out = dict(engine=a.engine, model=a.model, config=vars(a), info=info, levels=[])
        for i, conc in enumerate(levels):
            r = run_level(conc, a.duration, i)
            out["levels"].append(r)
            print(json.dumps(r), flush=True)
        if a.engine == "gcpu":
            out["server_states"] = {pid: open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0] for pid in server_pids}
        path = os.path.join(logdir, f"cpuflat_{a.tag}_{a.engine}.json")
        json.dump(out, open(path, "w"), indent=1)
        print("wrote", path)
    finally:
        for pid in server_pids:
            try:
                os.kill(pid, signal.SIGCONT)
            except ProcessLookupError:
                pass
        for pr, pa in procs:
            try:
                pa.send(("quit",))
            except Exception:
                pass
        for pr, pa in procs:
            pr.join(timeout=10)
        if boot_p is not None:
            from smoke import stop
            stop(boot_p, f"gcpu_cpuflat_{a.tag}")
            if rdma_p is not None:
                rdma_p.wait(timeout=30)
        if vsrv is not None:
            os.killpg(vsrv.pid, signal.SIGTERM)
            try:
                vsrv.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(vsrv.pid, signal.SIGKILL)


if __name__ == "__main__":
    main()
