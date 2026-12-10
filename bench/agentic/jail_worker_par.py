"""A concurrent variant of sandbox/py/agentd_host.jail_worker (bench-local; agentd_host.py is not changed).

The stock worker answers agentd's jail ring one request at a time, so a slow command (e.g. a test run that hits the
120 s wall limit) blocks every other agent's host calls behind it (head-of-line blocking). This worker copies each
request out of its ring slot, frees the slot, runs the jail call on a thread pool, and publishes each response when
it is ready. agentd matches a response to its agent by (agent, task_id), so responses need not be in request order;
every request still gets exactly one response. Per-call semantics (command line, jail limits, output, timeout note,
changed/deleted files) are identical to agentd_host.jail_worker; NET requests use the egress-proxy jail as there.

usage: python3 jail_worker_par.py REGION [LOG] [THREADS]
"""
import json
import os
import struct
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402,F401  (pins the jail)
import agentd_host  # noqa: E402
from agentd_host import JQ_HDR, JR_HDR, TOOL_NAMES, Region, _sq  # noqa: E402


def run(name, log=None, threads=10, limits=None, poll_s=0.0005):
    import egress
    import jail
    r = Region(name)
    sock = "/tmp/agentd-%s-egress.sock" % name
    egress.Egress(sock, log_path=(log + ".egress") if log else None)
    lim = dict(wall_s=120, cpu_s=120, disk="1g")
    lim.update(limits or {})
    jl_off, jl_net = jail.Jail(limits=lim), jail.Jail(net_sock=sock, limits=lim)
    pub = threading.Lock()
    logl = threading.Lock()
    pool = ThreadPoolExecutor(max_workers=threads)

    def serve(task, agent, call, tool, place, cmd, files):
        t0 = time.time()
        net = place == 2
        if TOOL_NAMES[tool] == "webfetch":
            run_ = "curl -sSL --max-time 30 --max-filesize 5000000 -A gcpu-agent " + _sq(cmd)
            res = jl_net.run("exec 2>&1; " + run_, files={}, shell="/bin/bash")
            res["changed"], res["deleted"] = {}, []
        else:
            res = (jl_net if net else jl_off).run("exec 2>&1; cd /workspace; " + cmd, files=files, shell="/bin/bash")
        outb = res["out"].encode("utf-8", "replace")
        if res["killed"]:
            outb += b"\n(command timed out)"
        ch = [struct.pack("<I", len(res["changed"]))]
        for path, d in res["changed"].items():
            pb = path.encode("utf-8", "surrogateescape")
            ch += [struct.pack("<I", len(pb)), pb, struct.pack("<I", len(d)), d]
        dl_ = [struct.pack("<I", len(res["deleted"]))]
        for path in res["deleted"]:
            pb = path.encode("utf-8", "surrogateescape")
            dl_ += [struct.pack("<I", len(pb)), pb]
        chb, dlb = b"".join(ch), b"".join(dl_)
        room = r.jail_bytes - JR_HDR - len(chb) - len(dlb)
        outb = outb[:max(0, room)]
        with pub:
            rtail = r.g64("jr_tail")
            while rtail - r.g64("jr_head") >= r.njail:
                time.sleep(poll_s)
            ro = r.jr_off + (rtail % r.njail) * r.jail_bytes
            r.mm[ro + JR_HDR: ro + JR_HDR + len(outb)] = outb
            q = ro + JR_HDR + len(outb)
            r.mm[q: q + len(chb)] = chb
            r.mm[q + len(chb): q + len(chb) + len(dlb)] = dlb
            struct.pack_into("<QQIIiIII", r.mm, ro, 0, task, agent, call, res["exit"] if res["exit"] is not None else -1,
                             len(outb), len(chb), len(dlb))
            struct.pack_into("<Q", r.mm, ro, rtail + 1)
            r.s64("jr_tail", rtail + 1)
        if log:
            with logl, open(log, "a") as f:
                f.write(json.dumps(dict(t=time.time(), t_start=t0, task=task, call=call, tool=TOOL_NAMES[tool], net=net,
                                        cmd=cmd[:300], exit=res["exit"], wall=round(time.time() - t0, 3),
                                        changed=len(res["changed"]), deleted=len(res["deleted"]), files_in=len(files))) + "\n")

    def serve_safe(*a):
        try:
            serve(*a)
        except Exception as ex:  # noqa: BLE001
            print("jail_worker_par: request failed:", repr(ex), file=sys.stderr, flush=True)

    head = r.g64("jq_head")
    idle = 0
    while r.g32("state") == 1:
        if r.g64("jq_tail") <= head:
            idle += 1
            time.sleep(min(poll_s * (1 + idle // 64), 0.02))
            continue
        idle = 0
        off = r.jq_off + (head % r.njail) * r.jail_bytes
        seq, task, agent, call, tool, place, cmd_len, ws_len = struct.unpack_from("<QQIIIIII", r.mm, off)
        if seq != head + 1:
            time.sleep(poll_s)
            continue
        p = off + JQ_HDR
        cmd = bytes(r.mm[p: p + cmd_len]).decode("utf-8", "replace")
        p += cmd_len
        nf = struct.unpack_from("<I", r.mm, p)[0]
        p += 4
        files = {}
        for _ in range(nf):
            pl = struct.unpack_from("<I", r.mm, p)[0]; p += 4
            path = bytes(r.mm[p: p + pl]).decode("utf-8", "surrogateescape"); p += pl
            dl = struct.unpack_from("<I", r.mm, p)[0]; p += 4
            files[path] = bytes(r.mm[p: p + dl]); p += dl
        head += 1
        r.s64("jq_head", head)                      # the request is copied out: its slot is free again
        pool.submit(serve_safe, task, agent, call, tool, place, cmd, files)
    pool.shutdown(wait=False)


if __name__ == "__main__":
    run(sys.argv[1], log=sys.argv[2] if len(sys.argv) > 2 else None, threads=int(sys.argv[3]) if len(sys.argv) > 3 else 10)
