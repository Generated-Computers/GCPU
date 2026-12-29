#!/usr/bin/env python3
"""The chat API's request checks and its engine requests (no GPU, no model): bad input is a 400, never a server error;
a client that goes away frees its engine request, streaming or not."""
import asyncio
import json
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(os.path.dirname(HERE), "py")
sys.path[:0] = [os.path.join(PY, "frontend"), PY, os.path.join(os.path.dirname(os.path.dirname(HERE)), "core")]
import model_tok  # noqa: E402
import openai_api as oa  # noqa: E402
from gcpu_core import abi  # noqa: E402
from test_model_tok import Stub  # noqa: E402


class Enc(Stub):
    def apply_chat_template(self, msgs, **kw):
        return self.encode("".join("%s:%s\n" % (m["role"], m["content"]) for m in msgs))


class Lane:
    """Emits one token every 5 ms until max_new or a cancel."""
    geom = {"max_prompt": 100000}
    error = None

    def __init__(self):
        self.made, self.cancelled = {}, set()

    def new_id(self):
        return len(self.made) + 1

    def submit(self, rid, ids, max_new, cb, eos, **kw):
        self.made[rid] = 0
        self.parks = getattr(self, "parks", {})
        self.parks[rid] = kw.get("park")

        def run():
            for i in range(max_new):
                if rid in self.cancelled:
                    return
                time.sleep(0.005)
                self.made[rid] = i + 1
                cb([(i, 1000 + ord("w"), abi.TOK_FINAL | abi.TOK_LENGTH if i == max_new - 1 else 0)])
        threading.Thread(target=run, daemon=True).start()

    def cancel(self, rid):
        self.cancelled.add(rid)

    def forget(self, rid):
        pass


def service(lane=None):
    sp = {"<|im_start|>": 1, "<|im_end|>": 2, "<|endoftext|>": 3, "<tool_call>": 4, "</tool_call>": 5, "<think>": 6, "</think>": 7}
    t = Enc(sp, "<|im_end|>")
    return oa.ChatService(lane or Lane(), t, t, model_tok.ChatTokens(t), threading.Lock(), "m", 4096, asyncio.Semaphore(4))


def check_requests():
    chat = service()
    msgs = [{"role": "user", "content": "hi"}]
    bad = [dict(temperature="hot"), dict(temperature=float("nan")), dict(temperature=-1), dict(temperature=1e9),
           dict(seed="a"), dict(max_tokens=float("inf")), dict(max_tokens=10.5), dict(max_tokens=0), dict(n="x"),
           dict(stop=5), dict(stop=[1]), dict(stop=["s%d" % i for i in range(9)]), dict(top_p=float("nan")),
           dict(top_k=65), dict(top_k=-2), dict(stream_options=True), dict(chat_template_kwargs="x"), dict(n=0), dict(n=17)]
    for b in bad:
        try:
            chat.prepare(dict(messages=msgs, **b))
            raise SystemExit("accepted: %r" % b)
        except oa.BadRequest as ex:
            assert ex.code == 400, (b, ex.code)
    assert chat.prepare(dict(messages=msgs, n=16))["n"] == 16 and chat.prepare(dict(messages=msgs, n=None))["n"] == 1
    p = chat.prepare(dict(messages=msgs, max_completion_tokens=None, max_tokens=7, stop="", top_k=-1, temperature=0.5))
    assert p["max_new"] == 7 and p["stop"] == [] and p["top_k"] == 0 and p["temperature"] == 0.5, p
    p = chat.prepare(dict(messages=msgs, stop=["", "x"], max_tokens="12", top_k=64, seed=-5))
    assert p["stop"] == ["x"] and p["max_new"] == 12 and p["top_k"] == 64 and p["seed"] == (-5 & 0x7FFFFFFF), p
    print("PASS request checks: %d bad requests -> 400; null max_completion_tokens, empty stop, top_k -1" % len(bad))


def check_disconnect():
    try:
        import gcpu_serve
    except ImportError as ex:                           # fastapi / uvicorn not installed: the server is not either
        print("SKIP disconnect (%s)" % ex)
        return
    import types

    async def call(app, body, after, path="/v1/chat/completions"):
        sent = [False]

        async def receive():
            if not sent[0]:
                sent[0] = True
                return {"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}
            await asyncio.sleep(after)
            return {"type": "http.disconnect"}

        async def send(msg):
            pass
        scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1", "method": "POST",
                 "scheme": "http", "path": path, "raw_path": path.encode(), "query_string": b"",
                 "headers": [(b"content-type", b"application/json")], "client": ("127.0.0.1", 1),
                 "server": ("127.0.0.1", 2), "root_path": ""}
        await app(scope, receive, send)

    async def main():
        for path, body in (("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
                           ("/v1/completions", {"prompt": "hi"})):
            for n in (1, 3):
                for stream in (True, False):
                    lane = Lane()
                    app = gcpu_serve.create_app(types.SimpleNamespace(dead=False), service(lane), None, "m")
                    await call(app, dict(body, max_tokens=300, stream=stream, n=n), 0.2, path)
                    await asyncio.sleep(0.1)
                    made = list(lane.made.values())
                    assert len(made) == n and set(lane.made) <= lane.cancelled and max(made) < 150, (path, n, stream, made, lane.cancelled)
    asyncio.run(main())
    print("PASS a client that goes away: all its engine requests are cancelled (chat and text, n 1 and 3, streaming and not)")


def check_completions():
    """/v1/completions requests: bad ones are a 400; a prompt is text or token ids; the raw parser keeps only text."""
    chat = service()
    bad = [dict(prompt=""), dict(prompt=[]), dict(prompt=["a", "b"]), dict(prompt=[1, "x"]), dict(prompt=5), dict(),
           dict(prompt=[True]), dict(prompt=[-1]), dict(prompt="a", logprobs=2), dict(prompt="a", n=0), dict(prompt="a", n=17),
           dict(prompt="a", best_of=2), dict(prompt="a", suffix="b"), dict(prompt="a", max_tokens=0), dict(prompt="a", stop=5)]
    for b in bad:
        try:
            chat.prepare_completion(b)
            raise SystemExit("accepted: %r" % b)
        except oa.BadRequest as ex:
            assert ex.code == 400, (b, ex.code)
    p = chat.prepare_completion(dict(prompt="hi"))
    assert p["ids"] == [1000 + ord("h"), 1000 + ord("i")] and p["max_new"] == 16 and p["raw"] and not p["thinking"], p
    assert "echo" not in p and p["ckpt"] == 0 and p["tools"] == [], p
    p = chat.prepare_completion(dict(prompt=[[1001, 1002, 6]], max_tokens=3, echo=True, logprobs=None, stream=True))
    assert p["ids"] == [1001, 1002, 6] and p["max_new"] == 3 and p["echo"] == chat.tok_dec.decode([1001, 1002, 6]), p
    assert p["stream"], p
    rp = oa.RawParser(chat.tok_dec, chat.ct)                   # <think> is not reasoning here; <|im_end|> is not text
    out = [x for t in (1000 + ord("a"), 6, 1000 + ord("b"), 2) for x in rp.push(t)] + rp.finish()
    assert rp.content == "ab" and all(k == "content" for k, _ in out) and not rp.reasoning, (rp.content, out)
    print("PASS completions: %d bad requests -> 400; text and token-id prompts, echo, default max_tokens 16" % len(bad))


def check_metrics():
    """GET /metrics: valid Prometheus text (a HELP and TYPE per metric, legal names, counters end in _total)."""
    import re
    import gcpu_serve
    from gcpu_core import abi as a

    class C:
        geom = {"nblocks": 10, "nslots": 4, "block_size": 16, "max_model_len": 4096}

        def stats(self):
            return dict({k: 3 for k in a.STATS}, step_ns=2500000000, heartbeat=7, state=2)

    class RT:
        @staticmethod
        def cpu():
            return {"boot_cpu_s_since_ready": 0.0, "server_cpu_s": 2.5, "uptime_s": 9.0, "boot_pid": 11}
    lane = Lane()
    lane.c, lane.active = C(), lambda: 0
    text = gcpu_serve.prometheus(service(lane), None, RT)
    lines = text.strip().split("\n")
    names = [ln.split()[0] for ln in lines if not ln.startswith("#")]
    kinds = {ln.split()[2]: ln.split()[3] for ln in lines if ln.startswith("# TYPE")}
    assert names and len(names) == len(set(names)) == len(kinds), (len(names), len(kinds))
    assert all(re.fullmatch(r"[a-zA-Z_:][a-zA-Z0-9_:]*", n) for n in names), names
    assert all(n.endswith("_total") for n in names if kinds[n] == "counter"), [n for n in names if kinds[n] == "counter"]
    vals = {ln.split()[0]: float(ln.split()[1]) for ln in lines if not ln.startswith("#")}
    assert vals["gcpu_engine_step_seconds_total"] == 2.5 and vals["gcpu_engine_kv_free_blocks"] == 3, vals
    assert vals["gcpu_host_boot_cpu_seconds_since_ready"] == 0.0 and "gcpu_engine_pos_tried_0_total" not in vals, vals
    print("PASS metrics: %d Prometheus metrics, valid names and types" % len(names))


def check_parked_n():
    """--api-parked: n = 1 parks the answer for the next turn; with n > 1 no choice is parked or kept."""
    sp = {"<|im_start|>": 1, "<|im_end|>": 2, "<|endoftext|>": 3, "<tool_call>": 4, "</tool_call>": 5, "<think>": 6, "</think>": 7}
    t = Enc(sp, "<|im_end|>")
    for n, parked in ((3, 0), (1, 1)):
        lane = Lane()
        chat = oa.ChatService(lane, t, t, model_tok.ChatTokens(t), threading.Lock(), "m", 4096, asyncio.Semaphore(8), parked=4)

        async def run():
            p = chat.prepare(dict(messages=[{"role": "user", "content": "hi"}], max_tokens=3, n=n))
            p["scope"] = "tenant"
            return await chat.complete(p, asyncio.get_running_loop())
        r = asyncio.run(run())
        assert len(r["choices"]) == n and len(chat.conv._e) == parked, (n, len(chat.conv._e))
        assert list(lane.parks.values()) == [bool(parked)] * n, (n, lane.parks)
    print("PASS --api-parked: n=1 parks its answer; n=3 parks none and keeps none")


def check_rejects():
    """An engine rejection: a prompt too long for the context or the KV is the client's (400); any other reason means the
    server built a bad record (500), and every reason is named."""
    class Rejecting(Lane):
        def __init__(self, why):
            super().__init__()
            self.why = why

        def submit(self, rid, ids, max_new, cb, eos, **kw):
            self.made[rid] = 0
            threading.Thread(target=lambda: cb([(0, self.why, abi.TOK_REJECTED | abi.TOK_FINAL)]), daemon=True).start()
    for why, code in ((abi.REJECT_TOO_LONG, 400), (abi.REJECT_NO_CAPACITY, 400), (abi.REJECT_BAD_RECORD, 500),
                      (abi.REJECT_NOT_PARKED, 500), (abi.REJECT_DUPLICATE, 500), (abi.REJECT_LANE_CLOSED, 500)):
        chat = service(Rejecting(why))

        async def run():
            p = chat.prepare(dict(messages=[{"role": "user", "content": "hi"}], max_tokens=3))
            return await chat.complete(p, asyncio.get_running_loop())
        try:
            asyncio.run(run())
            raise SystemExit("reason %d accepted" % why)
        except oa.BadRequest as ex:
            assert ex.code == code and "?" not in str(ex) and ex.etype == ("invalid_request_error" if code == 400 else
                                                                         "server_error"), (why, ex.code, str(ex), ex.etype)
    print("PASS engine rejections: too long / no KV -> 400, the server's own bad records -> 500, every reason named")


def check_interval():
    """EngineLane with a stream interval: a request's first and final records go out at once, the rest at most every
    interval; a forgotten request's held records are dropped. (Driven through _route, as the poll thread does.)"""
    class Client:
        geom = {"max_prompt": 1000}

        def submit(self, *a, **k):
            pass

        def poll(self):
            return []
    got = []
    lane = oa.EngineLane(None, interval_s=0.05, client=Client())
    lane._stop = True                                        # the poll thread ends; the test drives _route itself
    lane._wake.set()
    lane.th.join(2)
    lane.submit(1, [1], 10, lambda recs: got.append([r[0] for r in recs]), [])
    lane.submit(2, [1], 10, lambda recs: got.append(["b%d" % r[0] for r in recs]), [])
    t = lane._t_flush = 100.0
    lane._route({1: [(0, 5, 0)]}, t + 0.001)                 # first record: at once
    lane._route({1: [(1, 5, 0)]}, t + 0.002)                 # held
    lane._route({1: [(2, 5, 0)]}, t + 0.003)                 # held
    assert got == [[0]], got
    lane._route({1: [(3, 5, 0)]}, t + 0.06)                  # the interval has passed: everything held
    assert got == [[0], [1, 2, 3]], got
    lane._route({2: [(0, 5, 0)]}, t + 0.061)                 # request 2's first: at once
    lane._route({2: [(1, 5, 0)]}, t + 0.062)
    lane._route({1: [(4, 5, abi.TOK_FINAL)]}, t + 0.063)     # final: at once (not request 2's held record)
    assert got == [[0], [1, 2, 3], ["b0"], [4]], got
    lane.forget(2)
    lane._route({}, t + 0.2)
    assert got == [[0], [1, 2, 3], ["b0"], [4]] and not lane._held, (got, lane._held)
    print("PASS stream interval: first and final records at once, the rest held for the interval; cancel drops them")


if __name__ == "__main__":
    check_requests()
    check_rejects()
    check_interval()
    check_parked_n()
    check_completions()
    check_metrics()
    check_disconnect()
