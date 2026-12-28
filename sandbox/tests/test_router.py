#!/usr/bin/env python3
"""gcpu_router against stand-in servers (no GPU, no model): a conversation stays on one server, conversations spread,
a busy server's requests go to the next, a client that goes away cancels the server's request, a server that is down
is skipped, agent task ids are unique and every call about a task reaches its server, /metrics labels each server."""
import asyncio
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "py", "frontend"))
from aiohttp import ClientSession, web  # noqa: E402
import gcpu_router  # noqa: E402

PORT0 = int(os.environ.get("ROUTER_TEST_PORT", "18970"))


def server(i, st):
    """A stand-in gcpu_serve: chat (streaming or not, max_tokens chunks, `delay` s apart), health, metrics, tasks."""
    async def chat(request):
        body = await request.json()
        st["active"] += 1
        try:
            n, delay = body.get("max_tokens", 3), body.get("delay", 0)
            if body.get("stream"):
                resp = web.StreamResponse(headers={"content-type": "text/event-stream"})
                await resp.prepare(request)
                for _ in range(n):
                    await resp.write(b'data: {"choices":[{"index":0,"delta":{"content":"s%d "}}]}\n\n' % i)
                    await asyncio.sleep(delay)
                await resp.write(b"data: [DONE]\n\n")
                return resp
            await asyncio.sleep(delay)
            return web.json_response({"choices": [{"index": 0, "message": {"content": "s%d" % i}}], "server": i})
        except asyncio.CancelledError:
            st["cancelled"] += 1
            raise
        finally:
            st["active"] -= 1

    async def create(request):
        st["tasks"] += 1
        return web.json_response({"id": str(st["tasks"]), "status": "queued", "server": i}, status=201)

    async def task(request):
        tid = request.match_info["tid"]
        if not tid.isdigit() or int(tid) > st["tasks"]:
            return web.json_response({"error": {"message": "no such task"}}, status=404)
        return web.json_response({"id": tid, "status": "done", "server": i})

    async def events(request):
        resp = web.StreamResponse(headers={"content-type": "text/event-stream"})
        await resp.prepare(request)
        tid = request.match_info["tid"]
        await resp.write(("id: 0\nevent: turn\ndata: %s\n\n" % json.dumps({"kind": "turn", "n": 1})).encode())
        await resp.write(("event: done\ndata: %s\n\n" % json.dumps({"id": tid, "status": "done", "server": i})).encode())
        return resp

    async def diff(request):
        return web.Response(text="diff of task %s on server %d\n" % (request.match_info["tid"], i))

    async def list_tasks(request):
        return web.json_response({"data": [{"id": str(k), "status": "done"} for k in range(1, st["tasks"] + 1)]})

    async def health(request):
        return web.json_response({"ok": True})

    async def metrics(request):
        return web.Response(text="# HELP gcpu_api_requests_total r\n# TYPE gcpu_api_requests_total counter\n"
                                 "gcpu_api_requests_total %d\n" % st["tasks"])
    app = web.Application()
    app.router.add_post("/v1/chat/completions", chat)
    app.router.add_post("/v1/agent/tasks", create)
    app.router.add_get("/v1/agent/tasks", list_tasks)
    app.router.add_get("/v1/agent/tasks/{tid}", task)
    app.router.add_get("/v1/agent/tasks/{tid}/events", events)
    app.router.add_get("/v1/agent/tasks/{tid}/diff", diff)
    app.router.add_get("/health", health)
    app.router.add_get("/metrics", metrics)
    return app


async def start(app, port):
    runner = web.AppRunner(app, handler_cancellation=True)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", port).start()
    return runner


async def main():
    N = 3
    st = [dict(active=0, cancelled=0, tasks=0) for _ in range(N)]
    runners = [await start(server(i, st[i]), PORT0 + 1 + i) for i in range(N)]
    r = gcpu_router.Router(["http://127.0.0.1:%d" % (PORT0 + 1 + i) for i in range(N)], slack=2, health_s=0.5)
    rr = await start(r.app(), PORT0)
    base = "http://127.0.0.1:%d" % PORT0
    async with ClientSession() as s:
        async def chat(msgs, **kw):
            async with s.post(base + "/v1/chat/completions", json=dict(model="m", messages=msgs, **kw)) as resp:
                text = await resp.text()
                return int(resp.headers["x-gcpu-server"]), resp.status, text

        # 1. a conversation stays on one server; conversations spread
        homes = []
        for c in range(30):
            m1 = [{"role": "system", "content": "agent %d" % (c % 5)}, {"role": "user", "content": "task %d" % c}]
            a, st1, _ = await chat(m1)
            b, st2, _ = await chat(m1 + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "next"}])
            assert st1 == st2 == 200 and a == b, (c, a, b)
            homes.append(a)
        assert len(set(homes)) == N, homes
        print("PASS a conversation stays on its server (30 conversations, 2 turns each); they use all %d servers" % N)

        # 2. a busy server's requests go to the next server in their ranking
        msgs = [{"role": "user", "content": "the same start"}]
        got = await asyncio.gather(*[chat(msgs, stream=True, max_tokens=5, delay=0.05) for _ in range(12)])
        used = {g[0] for g in got}
        assert len(used) >= 2 and all(g[1] == 200 and g[2].count("data: ") == 6 for g in got), (used, got[:2])
        print("PASS 12 concurrent requests of one conversation, slack 2: they used %d servers; streams complete" % len(used))

        # 3. a client that goes away cancels the server's request
        before = sum(x["cancelled"] for x in st)
        async with ClientSession() as s2:
            async with s2.post(base + "/v1/chat/completions", json=dict(model="m", messages=[{"role": "user", "content": "go away"}],
                                                                       stream=True, max_tokens=200, delay=0.02)) as resp:
                await resp.content.readany()
        await asyncio.sleep(0.5)
        assert sum(x["cancelled"] for x in st) == before + 1 and sum(x["active"] for x in st) == 0, st
        print("PASS a client that goes away: the server's request is cancelled")

        # 4. agent tasks: unique ids, every call reaches the task's server
        made = []
        for _ in range(6):
            async with s.post(base + "/v1/agent/tasks", json={"prompt": "x"}) as resp:
                d = await resp.json()
                assert resp.status == 201, d
                made.append((d["id"], d["server"]))
        ids = [x[0] for x in made]
        assert len(set(ids)) == 6 and len({x[1] for x in made}) >= 2, made
        for tid, srv in made:
            assert int(tid) % N == srv, (tid, srv)
            async with s.get(base + "/v1/agent/tasks/" + tid) as resp:
                d = await resp.json()
                assert d["id"] == tid and d["server"] == srv, (tid, srv, d)
            async with s.get(base + "/v1/agent/tasks/%s/events" % tid) as resp:
                ev = await resp.text()
                done = json.loads(ev.split("event: done\ndata: ")[1].split("\n")[0])
                assert done["id"] == tid and done["server"] == srv and "event: turn" in ev, ev
            async with s.get(base + "/v1/agent/tasks/%s/diff" % tid) as resp:
                assert (await resp.text()).startswith("diff of task %d on server %d" % (int(tid) // N, srv))
        async with s.get(base + "/v1/agent/tasks") as resp:
            listed = [x["id"] for x in (await resp.json())["data"]]
            assert sorted(listed, key=int) == sorted(ids, key=int), (listed, ids)
        print("PASS agent tasks: 6 unique ids over %d servers; get, events, diff and the list reach the right server" % len({x[1] for x in made}))

        # 5. metrics: the router's counters and each server's, labelled
        async with s.get(base + "/metrics") as resp:
            mt = await resp.text()
        for i in range(N):
            assert 'gcpu_router_requests_total{server="%d"}' % i in mt and 'gcpu_api_requests_total{server="%d"}' % i in mt, mt
        assert mt.count("# TYPE gcpu_api_requests_total counter") == 1
        print("PASS /metrics: router counters and every server's metrics, with a server label")

        # 6. a server that is down is skipped (retried at once, then by the health check)
        down = homes[0]
        await runners[down].cleanup()
        conv = [m for m in range(30) if homes[m] == down][:5]
        for c in conv:
            m1 = [{"role": "system", "content": "agent %d" % (c % 5)}, {"role": "user", "content": "task %d" % c}]
            srv, code, _ = await chat(m1)
            assert code == 200 and srv != down, (c, srv, code)
        await asyncio.sleep(1.2)
        async with s.get(base + "/health") as resp:
            h = await resp.json()
            assert h["ok"] and not h["servers"][down]["healthy"] and sum(x["healthy"] for x in h["servers"]) == N - 1, h
        print("PASS server %d down: its conversations went to the others; the health check marks it down" % down)
    await rr.cleanup()
    for i, x in enumerate(runners):
        if i != down:
            await x.cleanup()
    print("ALL PASS")


if __name__ == "__main__":
    asyncio.run(main())
