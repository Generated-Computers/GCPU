#!/usr/bin/env python3
"""gcpu_router: one OpenAI-compatible endpoint in front of several gcpu_serve servers (for example one per GPU).

    python gcpu_router.py --backends http://127.0.0.1:8811,http://127.0.0.1:8812 --port 8800

- Chat and text completions go to the server that already holds the conversation: the route is a rendezvous hash
  of (API key, model, the start of the conversation: its system messages and first user message, or the first
  characters of a prompt). Later turns and other requests with the same instructions land where their prefix is
  cached (and, with --api-parked, where the previous answer is parked). If that server has more requests in flight
  than the least busy one plus --slack, the request goes to the next server in its ranking instead.
- Agent tasks go to the least busy server (requests in flight, then tasks started there). Task ids are made unique across servers (id * servers + server index)
  and every call about a task goes to the server that runs it; GET /v1/agent/tasks lists the tasks of all servers.
- A server that refuses connections or fails its health check (GET /health, every --health-s) is skipped until it
  passes again; a request whose connection fails before any answer is retried on the next server.
- A client that goes away closes the server's request too, so the engine cancels it.
- GET /metrics: the router's counters, then each server's metrics with a server="i" label. GET /health: all servers.
Streaming answers are passed through as they arrive; the x-gcpu-server header says which server answered. Headers
that carry the API key are passed through: each server checks them.
"""
import argparse
import asyncio
import hashlib
import json
import re
import time

from aiohttp import ClientError, ClientSession, ClientTimeout, TCPConnector, web

PASS_HEADERS = ("authorization", "x-api-key", "content-type", "accept")
TASK_PATH = re.compile(r"^/v1/agent/tasks/(\d+)(/.*)?$")


class Backend:
    def __init__(self, i, url):
        self.i, self.url = i, url.rstrip("/")
        self.inflight = self.requests = self.errors = self.tasks = 0
        self.healthy, self.checked = True, 0.0


class Router:
    def __init__(self, urls, slack=8, prefix_chars=4096, health_s=5.0, timeout_s=3600):
        self.b = [Backend(i, u) for i, u in enumerate(urls)]
        self.slack, self.prefix_chars, self.health_s = slack, prefix_chars, health_s
        self.timeout = ClientTimeout(total=timeout_s, sock_connect=10)
        self.session = None
        self.t0 = time.time()

    # ---- routing
    def key(self, request, body):
        """What decides the server: the API key, the model and the start of the conversation."""
        auth = request.headers.get("authorization", "") + "|" + request.headers.get("x-api-key", "")
        if not isinstance(body, dict):
            return (auth + "|?").encode()
        lead = body.get("messages")
        if isinstance(lead, list):
            k = 0
            while k < len(lead) and isinstance(lead[k], dict) and lead[k].get("role") in ("system", "developer"):
                k += 1
            head = json.dumps([lead[:k + 1], body.get("tools")], sort_keys=True, default=str)
        else:
            p = body.get("prompt")
            if isinstance(p, list) and len(p) == 1 and isinstance(p[0], (str, list)):
                p = p[0]
            head = p if isinstance(p, str) else json.dumps(p if isinstance(p, list) else None)[:self.prefix_chars]
        return ("%s|%s|%s" % (auth, body.get("model"), head[:self.prefix_chars])).encode()

    def ranking(self, key):
        live = [b for b in self.b if b.healthy] or list(self.b)
        return sorted(live, key=lambda b: hashlib.blake2b(key + b.url.encode(), digest_size=8).digest(), reverse=True)

    def pick(self, key):
        """The highest-ranked server unless it has more than slack requests in flight beyond the least busy one."""
        ranked = self.ranking(key)
        least = min(b.inflight for b in ranked)
        order = [b for b in ranked if b.inflight <= least + self.slack]
        return order + [b for b in ranked if b not in order]

    def least_busy(self):
        """Servers by requests in flight, then agent tasks started there (a task runs long after its request)."""
        live = [b for b in self.b if b.healthy] or list(self.b)
        return sorted(live, key=lambda b: (b.inflight, b.tasks, b.i))

    # ---- proxying
    async def forward(self, request, backends, body_bytes, path=None, rewrite_for=None):
        """Send the request to the first server that accepts the connection; pass the answer through. rewrite_for(b):
        a function applied to the answer of server b (JSON body, or each line of an event stream)."""
        headers = {k: v for k, v in request.headers.items() if k.lower() in PASS_HEADERS}
        last = None
        for b in backends:
            rewrite = rewrite_for(b) if rewrite_for else None
            resp = None                                       # set once the answer has started: no retry after that
            b.inflight += 1
            b.requests += 1
            try:
                async with self.session.request(request.method, b.url + (path or request.path_qs), data=body_bytes,
                                                headers=headers) as r:
                    ct = r.headers.get("content-type", "")
                    if "text/event-stream" in ct:
                        resp = web.StreamResponse(status=r.status, headers={"content-type": ct, "cache-control": "no-cache",
                                                                             "x-gcpu-server": str(b.i)})
                        await resp.prepare(request)
                        if rewrite is None:
                            async for chunk in r.content.iter_any():
                                await resp.write(chunk)
                        else:
                            async for line in r.content:              # agent events: task ids rewritten
                                await resp.write(rewrite(line))
                        await resp.write_eof()
                        return resp
                    data = await r.read()
                    if rewrite is not None and "json" in ct:
                        data = rewrite(data)
                    out = web.Response(status=r.status, body=data, headers={"x-gcpu-server": str(b.i)})
                    if ct:
                        out.headers["content-type"] = ct
                    return out
            except (ClientError, ConnectionError, asyncio.TimeoutError) as ex:
                b.errors += 1
                last = ex
                if resp is not None:                          # broke off mid-answer: end it there
                    return resp
                if request.transport is None or request.transport.is_closing():
                    raise
                if isinstance(ex, asyncio.TimeoutError):
                    break                                     # it may still be running there: do not send it twice
                b.healthy = False                             # refused or reset before an answer: try the next one
            finally:
                b.inflight -= 1
        return web.json_response({"error": {"message": "no server answered: %r" % (last,), "type": "server_error"}}, status=503)

    async def generate(self, request):
        body_bytes = await request.read()
        try:
            body = json.loads(body_bytes) if body_bytes else None
        except ValueError:
            body = None
        return await self.forward(request, self.pick(self.key(request, body)), body_bytes)

    # ---- agent tasks: router id = server id * servers + server index
    def task_rewrite(self, bi):
        n = len(self.b)

        def fix(o):
            if isinstance(o, dict):
                v = o.get("id")
                if ("status" in o or "prompt_tokens" in o) and (isinstance(v, int) and not isinstance(v, bool) or
                                                               isinstance(v, str) and v.isdigit()):
                    k = int(v) * n + bi
                    o = dict(o, id=str(k) if isinstance(v, str) else k)
                return {k: fix(v) if k == "data" else v for k, v in o.items()}
            if isinstance(o, list):
                return [fix(x) for x in o]
            return o

        def rewrite(raw):
            if raw.startswith(b"data: "):
                try:
                    return b"data: " + json.dumps(fix(json.loads(raw[6:])), ensure_ascii=False).encode() + b"\n"
                except ValueError:
                    return raw
            try:
                return json.dumps(fix(json.loads(raw)), ensure_ascii=False).encode()
            except ValueError:
                return raw
        return rewrite

    async def create_task(self, request):
        body = await request.read()
        resp = await self.forward(request, self.least_busy(), body, rewrite_for=lambda b: self.task_rewrite(b.i))
        if resp.status == 201 and resp.headers.get("x-gcpu-server", "").isdigit():
            self.b[int(resp.headers["x-gcpu-server"])].tasks += 1
        return resp

    async def task(self, request):
        m = TASK_PATH.match(request.path)
        rid, rest = int(m.group(1)), m.group(2) or ""
        n = len(self.b)
        b = self.b[rid % n]
        q = ("?" + request.query_string) if request.query_string else ""
        return await self.forward(request, [b], await request.read(), path="/v1/agent/tasks/%d%s%s" % (rid // n, rest, q),
                                  rewrite_for=None if rest == "/diff" else (lambda b: self.task_rewrite(b.i)))

    async def list_tasks(self, request):
        headers = {k: v for k, v in request.headers.items() if k.lower() in PASS_HEADERS}
        out, status = [], 200

        async def one(b):
            try:
                async with self.session.get(b.url + "/v1/agent/tasks", headers=headers) as r:
                    if r.status != 200:
                        return r.status, []
                    d = json.loads(self.task_rewrite(b.i)(await r.read()))
                    return 200, d.get("data", [])
            except (ClientError, ConnectionError, asyncio.TimeoutError, ValueError):
                return 502, []
        for st, data in await asyncio.gather(*[one(b) for b in self.b if b.healthy]):
            out += data
            if st in (401, 403):
                status = st
        if status != 200:
            return web.json_response({"error": {"message": "missing or invalid API key", "type": "authentication_error"}},
                                     status=status)
        return web.json_response({"data": out})

    # ---- health, models, metrics
    async def check(self, b):
        try:
            async with self.session.get(b.url + "/health", timeout=ClientTimeout(total=5)) as r:
                d = await r.json(content_type=None)
                b.healthy = r.status == 200 and bool(d.get("ok", True))
        except (ClientError, ConnectionError, asyncio.TimeoutError, ValueError):
            b.healthy = False
        b.checked = time.time()

    async def health_loop(self):
        while True:
            await asyncio.gather(*[self.check(b) for b in self.b])
            await asyncio.sleep(self.health_s)

    async def health(self, request):
        ok = any(b.healthy for b in self.b)
        return web.json_response({"ok": ok, "servers": [dict(url=b.url, healthy=b.healthy, inflight=b.inflight) for b in self.b]},
                                 status=200 if ok else 503)

    async def models(self, request):
        return await self.forward(request, self.least_busy(), None)

    async def metrics(self, request):
        headers = {k: v for k, v in request.headers.items() if k.lower() in PASS_HEADERS}
        lines = []

        def metric(name, kind, help_, samples):
            lines.append("# HELP %s %s\n# TYPE %s %s" % (name, help_, name, kind))
            lines.extend('%s{server="%d"} %s' % (name, i, v) for i, v in samples)
        metric("gcpu_router_requests_total", "counter", "requests sent to each server", [(b.i, b.requests) for b in self.b])
        metric("gcpu_router_errors_total", "counter", "connection errors per server", [(b.i, b.errors) for b in self.b])
        metric("gcpu_router_inflight", "gauge", "requests in flight per server", [(b.i, b.inflight) for b in self.b])
        metric("gcpu_router_tasks_total", "counter", "agent tasks started on each server", [(b.i, b.tasks) for b in self.b])
        metric("gcpu_router_server_up", "gauge", "1 if the server passed its last health check", [(b.i, int(b.healthy)) for b in self.b])
        seen = set()

        async def one(b):
            try:
                async with self.session.get(b.url + "/metrics", headers=headers, timeout=ClientTimeout(total=10)) as r:
                    return b.i, (await r.text()) if r.status == 200 else ""
            except (ClientError, ConnectionError, asyncio.TimeoutError):
                return b.i, ""
        for i, text in await asyncio.gather(*[one(b) for b in self.b]):
            for ln in text.splitlines():
                if ln.startswith("#"):
                    name = ln.split()[2] if len(ln.split()) > 2 else ""
                    if (ln.split()[1], name) in seen:
                        continue
                    seen.add((ln.split()[1], name))
                    lines.append(ln)
                elif ln:
                    name, _, value = ln.partition(" ")
                    if "{" in name:
                        name = name.replace("{", '{server="%d",' % i, 1)
                    else:
                        name = '%s{server="%d"}' % (name, i)
                    lines.append(name + " " + value)
        return web.Response(text="\n".join(lines) + "\n", content_type="text/plain")

    # ---- app
    def app(self):
        app = web.Application(client_max_size=256 << 20)
        app.router.add_post("/v1/chat/completions", self.generate)
        app.router.add_post("/v1/completions", self.generate)
        app.router.add_get("/v1/models", self.models)
        app.router.add_get("/health", self.health)
        app.router.add_get("/metrics", self.metrics)
        app.router.add_post("/v1/agent/tasks", self.create_task)
        app.router.add_get("/v1/agent/tasks", self.list_tasks)
        app.router.add_route("*", "/v1/agent/tasks/{tail:.*}", self.task)

        async def start(app):
            self.session = ClientSession(timeout=self.timeout, connector=TCPConnector(limit=0, force_close=False))
            app["health"] = asyncio.ensure_future(self.health_loop())

        async def stop(app):
            app["health"].cancel()
            await self.session.close()
        app.on_startup.append(start)
        app.on_cleanup.append(stop)
        return app


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backends", required=True, help="comma-separated gcpu_serve URLs, e.g. http://127.0.0.1:8811,...")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8800)
    ap.add_argument("--slack", type=int, default=8,
                    help="in-flight requests a conversation's server may have beyond the least busy one before the next takes it")
    ap.add_argument("--prefix-chars", type=int, default=4096, help="characters of the conversation's start that pick the server")
    ap.add_argument("--health-s", type=float, default=5.0)
    a = ap.parse_args(argv)
    r = Router([u for u in a.backends.split(",") if u], slack=a.slack, prefix_chars=a.prefix_chars, health_s=a.health_s)
    print(json.dumps(dict(event="routing", url="http://%s:%d" % (a.host, a.port), servers=[b.url for b in r.b])), flush=True)
    web.run_app(r.app(), host=a.host, port=a.port, print=None, handler_cancellation=True)


if __name__ == "__main__":
    main()
