"""Baseline variant (run_baseline.py --bash-jail): every bash call runs as a real process in the jail, like opencode
does; the other tools (read/write/edit/glob/grep/list/todo/powershell/skill/task) still run on the host build of the
agent core. A turn without bash calls goes through the agent core unchanged. In a turn with bash calls, each call
runs on its own: bash in the jail, any other call as a one-call turn on the agent core; the RESUME ids are then
built here the way sbx_agent_resume builds them (same segments, same 30000-byte result cap, HF tokenizer, which is
exact against the agent core's tokenizer).

Policy note: bash commands are not classified here (opencode does not classify either): a network command simply
fails in the offline jail instead of being denied with the policy's message.
"""
import ctypes
import time

import common
from run_baseline import (AG_ESCALATE, AG_SPAWN, Q4_ENDOFTEXT, Q4_IM_END, Q4_IM_START, Q4_THINK, Q4_THINK_END, MAX_PROMPT,
                          Runner)
import agentd_host

NOTE = b"\n\n(Output was truncated: it exceeded 30000 characters.)"


def cap_result(d):
    if len(d) <= 30000:
        return d
    keep = 30000
    while keep > 0 and (d[keep] & 0xC0) == 0x80:
        keep -= 1
    return d[:keep] + NOTE


class BashJailRunner(Runner):
    def result_full(self, h, k):
        fn, nfn = ctypes.c_void_p(), ctypes.c_uint32()
        pl, vd, ex = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        rp, rn = ctypes.c_void_p(), ctypes.c_uint32()
        with self.host.lock:
            self.host.L.sbx_agent_call_info(h, k, ctypes.byref(fn), ctypes.byref(nfn), ctypes.byref(pl), ctypes.byref(vd),
                                            ctypes.byref(ex), ctypes.byref(rp), ctypes.byref(rn))
            return ctypes.string_at(rp, rn.value) if 0 < rn.value < (1 << 28) else b""

    def resume_ids(self, results):
        ids = self.enc("\n")
        for r in results:
            ids += [Q4_IM_START] + self.enc("tool\n" + cap_result(r).decode("utf-8", "replace") + "\n") + [Q4_IM_END] + self.enc("\n")
        return ids + [Q4_IM_START] + self.enc("assistant\n") + [Q4_THINK, Q4_THINK_END]

    def run_core(self, h, rec, task_id, prefix, depth, nchild, turn):
        """Run the agent core's current turn to the end (escalations to the jail, subagents)."""
        st = self.host.run(h)
        while st in (AG_ESCALATE, AG_SPAWN):
            if st == AG_ESCALATE:
                tool, cmd, place = self.host.pending(h)
                rec["escalations"].append(dict(turn=turn, place=agentd_host.PLACE.get(place, place), cmd=cmd[:300], depth=depth))
                out, ex = self.jail_call(h, task_id, cmd, rec)
                st = self.host.done(h, out, ex)
            else:
                prm = self.host.params(h, 0)
                out, ex = self.subagent(h, rec, task_id, prefix, depth, nchild,
                                        prm.get("prompt", b"").decode("utf-8", "replace"))
                st = self.host.done(h, out, ex)

    def agent_loop(self, h, ctx, rec, task_id, prefix, depth, nchild):
        a = self.a
        turn_limit = agentd_host.PROFILES[common.PROFILE][9] or 50
        turns = 0
        while True:
            if len(ctx) >= common.MAX_MODEL_LEN:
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
            turns += 1
            text = self.tok.decode([x for x in gen if x not in (Q4_IM_END, Q4_ENDOFTEXT)], skip_special_tokens=False)
            if depth == 0:
                rec["turns"].append(round(time.time() - rec["t0"], 2))
                rec.setdefault("turn_text", []).append(text[:6000])
            if nc == 0 or turns > turn_limit:
                if depth == 0:
                    rec["final"] = text[-800:]
                return text, "final"
            names = [self.host.call_info(h, k, with_out=False)["tool"] for k in range(nc)]
            calls_out = rec["calls"] if depth == 0 else rec["sub_calls"]
            if "bash" not in names:
                # no bash: the agent core runs the turn as usual
                task_calls = [k for k in range(nc) if names[k] == "task" and "prompt" in self.host.params(h, k)]
                spawn_i = 0
                st = self.host.run(h)
                while st in (AG_ESCALATE, AG_SPAWN):
                    if st == AG_ESCALATE:
                        tool, cmd, place = self.host.pending(h)
                        rec["escalations"].append(dict(turn=turns, place=agentd_host.PLACE.get(place, place), cmd=cmd[:300], depth=depth))
                        out, ex = self.jail_call(h, task_id, cmd, rec)
                        st = self.host.done(h, out, ex)
                    else:
                        k = task_calls[spawn_i] if spawn_i < len(task_calls) else None
                        spawn_i += 1
                        prompt = self.host.params(h, k).get("prompt", b"").decode("utf-8", "replace") if k is not None else ""
                        out, ex = self.subagent(h, rec, task_id, prefix, depth, nchild, prompt)
                        st = self.host.done(h, out, ex)
                for k in range(nc):
                    c = self.host.call_info(h, k)
                    c.update(turn=turns, call=k)
                    calls_out.append(c)
                res = self.host.resume(h)
            else:
                params = [self.host.params(h, k) for k in range(nc)]
                results = []
                for k in range(nc):
                    if names[k] == "bash" and "command" in params[k]:
                        cmd = params[k]["command"].decode("utf-8", "replace")
                        rec["escalations"].append(dict(turn=turns, place="JAIL", cmd=cmd[:300], depth=depth))
                        out, ex = self.jail_call(h, task_id, cmd, rec)
                        results.append(out)
                        calls_out.append(dict(tool="bash", place="JAIL", verdict="allow", exit=ex, turn=turns, call=k,
                                              out=out[:300].decode("utf-8", "replace")))
                        continue
                    # any other call: a one-call turn on the agent core (same parse: the template's own rendering)
                    body = "".join("<parameter=%s>\n%s\n</parameter>\n" % (pn, pv.decode("utf-8", "surrogateescape"))
                                   for pn, pv in params[k].items())
                    txt = "<tool_call>\n<function=%s>\n%s</function>\n</tool_call>" % (names[k] or "", body)
                    ids = self.tok(txt, add_special_tokens=False)["input_ids"] + [Q4_IM_END]
                    n1 = self.host.begin(h, ids)
                    if n1 != 1:
                        results.append(b"Error: malformed tool call (expected <function=NAME> with <parameter=...> blocks).")
                        calls_out.append(dict(tool=names[k], place="INVALID", verdict="allow", exit=1, turn=turns, call=k, out=""))
                        continue
                    self.run_core(h, rec, task_id, prefix, depth, nchild, turns)
                    results.append(self.result_full(h, 0))
                    c = self.host.call_info(h, 0)
                    c.update(turn=turns, call=k)
                    calls_out.append(c)
                res = self.resume_ids(results)
            if len(res) > MAX_PROMPT:
                res = res[:MAX_PROMPT]
            ctx = ctx + res

    def run_task(self, t, task_id):
        rec = super().run_task(t, task_id)
        # the agent core's own counters include the one-call turns: count from the recorded calls instead
        cs = rec["calls"]
        rec["stats"] = dict(turns=len(rec["turns"]), calls=len(cs), gpu=sum(c["place"] == "GPU" for c in cs),
                            jail=sum(c["place"] == "JAIL" for c in cs), net=sum(c["place"] == "NET" for c in cs),
                            denied=sum(c["verdict"] != "allow" for c in cs), invalid=sum(c["place"] == "INVALID" for c in cs))
        return rec
