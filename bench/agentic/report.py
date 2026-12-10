"""Aggregate harness results into markdown tables (results/tables.md) for REPORT.md.

usage: python3 bench/agentic/report.py --gcpu gcpu_r1,gcpu_r2 --base base_r1,base_r2 [--variant basebj_r1]
"""
import argparse
import json
import os
import statistics
from collections import Counter

import common

PLACES = ("GPU", "JAIL", "NET", "HOSTFS", "DEVICE", "INVALID")


def load(tag):
    return json.load(open(os.path.join(common.RESULTS, tag + ".json")))


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = max(0, min(len(xs) - 1, int(round(q * (len(xs) - 1)))))
    return xs[k]


def end_reason(t):
    st = t.get("stats") or {}
    errs = " ".join(t.get("errors") or [])
    if not t.get("done"):
        return "not finished"
    if "context is full" in errs:
        return "context full"
    if st.get("turns", 0) > 40:
        return "turn limit"
    return "final answer"


def host_cpu(s):
    if s["stack"] == "gcpu":
        return dict(boot_frozen=s["boot_cpu_s_while_frozen"], jail_worker=s["jail_worker_cpu_s_with_jails"],
                    driver=s["driver_cpu_s"])
    return dict(server=s["server_cpu_s"], driver=s["driver_cpu_s"], jails=s["jail_children_cpu_s"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gcpu", default="gcpu_r1")
    ap.add_argument("--base", default="base_r1")
    ap.add_argument("--variant", default="")
    ap.add_argument("--report", action="store_true", help="also render REPORT.md (report_text.py)")
    a = ap.parse_args()
    runs = [(tag, load(tag)) for tag in (a.gcpu.split(",") + a.base.split(",") + [x for x in a.variant.split(",") if x]) if tag]
    names = common.task_names()
    meta = {n: common.load_task(n)["meta"] for n in names}
    L = []
    # ---- headline
    L.append("### Pass rate (pass@1 per run)\n")
    L.append("| run | stack | passed | finished | run wall (s) | generated tokens | tokens/s (run) | tasks/hour |")
    L.append("|---|---|---|---|---|---|---|---|")
    for tag, d in runs:
        s = d["summary"]
        gt = s.get("gen_tokens", s.get("gen_tokens_retok"))
        L.append("| %s | %s | **%d/%d** | %d | %.0f | %d%s | %.0f | %.0f |" % (
            tag, s["stack"], s["passed"], s["tasks"], s["done"], s["run_wall_s"], gt, "" if "gen_tokens" in s else " (re-tok.)",
            gt / s["run_wall_s"], 3600 * s["tasks"] / s["run_wall_s"]))
    # ---- per stack, over runs
    L.append("\n### Per stack, over runs\n")
    L.append("| stack | runs | passed per run | mean | sd | pooled pass rate | tasks passed in every run | tasks never passed | failures: wrong final / turn limit / context full | turns cut off at max_new | denied calls |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    stacks = {}
    for tag, d in runs:
        stacks.setdefault(d["summary"]["stack"], []).append((tag, d))
    for st, rs in stacks.items():
        ps = [d["summary"]["passed"] for _, d in rs]
        allp = sum(1 for n in names if all(d["tasks"].get(n, {}).get("passed") for _, d in rs))
        nevp = sum(1 for n in names if not any(d["tasks"].get(n, {}).get("passed") for _, d in rs))
        fm = Counter()
        for _, d in rs:
            for n in names:
                t = d["tasks"].get(n, {})
                if not t.get("passed"):
                    fm[end_reason(t)] += 1
        cut = sum(t.get("cutoffs") or 0 for _, d in rs for t in d["tasks"].values())
        den = sum(t.get("denied") or 0 for _, d in rs for t in d["tasks"].values())
        L.append("| %s | %d | %s | %.2f | %.2f | %.1f%% | %d | %d | %d / %d / %d | %d | %d |" % (
            st, len(rs), ", ".join(map(str, ps)), statistics.mean(ps), statistics.stdev(ps) if len(ps) > 1 else 0.0,
            100.0 * sum(ps) / (40 * len(ps)), allp, nevp, fm["final answer"], fm["turn limit"], fm["context full"], cut, den))
    # ---- per task (compact: one cell per stack, one letter per run)
    L.append("\n### Per task\n")
    L.append("Per run: P = pass, f = wrong final answer, t = stopped at the 40-turn limit, c = context full. "
             "Wall = median task wall time over the stack's runs (GCPU: concurrent jail worker runs only).\n")
    groups = {}
    for tag, d in runs:
        groups.setdefault(d["summary"]["stack"], []).append((tag, d))
    gl = list(groups)
    L.append("| task | category | diff. | " + " | ".join("%s (%d runs)" % (g, len(groups[g])) for g in gl) + " | " +
             " | ".join("wall %s (s)" % g for g in gl[:2]) + " |")
    L.append("|---|---|---|" + "---|" * (len(gl) + min(2, len(gl))))
    code = {"final answer": "f", "turn limit": "t", "context full": "c", "not finished": "x", "missing": "-"}
    for n in names:
        cells, walls = [], []
        for g in gl:
            rs = groups[g]
            st = "".join("P" if d["tasks"].get(n, {}).get("passed") else code.get(end_reason(d["tasks"].get(n, {})), "?")
                         for _, d in rs)
            cells.append("%s %d/%d" % (st, st.count("P"), len(rs)))
        for g in gl[:2]:
            rs = [(t, d) for t, d in groups[g] if d["summary"].get("jail_worker", "par") == "par" or g != "gcpu"]
            ws_ = [d["tasks"][n]["wall_s"] for _, d in rs if d["tasks"].get(n, {}).get("wall_s") is not None]
            walls.append("%.0f" % statistics.median(ws_) if ws_ else "-")
        L.append("| %s | %s | %s | %s | %s |" % (n, meta[n].get("category"), meta[n].get("difficulty"), " | ".join(cells), " | ".join(walls)))
    # ---- pass by category
    L.append("\n### Pass rate by category\n")
    cats = sorted(set(m.get("category") for m in meta.values()))
    L.append("| category | tasks | " + " | ".join(tag for tag, _ in runs) + " |")
    L.append("|---|---|" + "---|" * len(runs))
    for c in cats:
        ns = [n for n in names if meta[n].get("category") == c]
        L.append("| %s | %d | %s |" % (c, len(ns), " | ".join(str(sum(1 for n in ns if d["tasks"].get(n, {}).get("passed"))) for _, d in runs)))
    # ---- agreement
    if len(runs) >= 2:
        L.append("\n### Agreement between runs (same task, both pass / both fail / differ)\n")
        L.append("| run A | run B | both pass | both fail | differ | identical turn count | identical call sequence | median index of first differing call |")
        L.append("|---|---|---|---|---|---|---|---|")
        for i in range(len(runs)):
            for j in range(i + 1, len(runs)):
                (ta, da), (tb, db) = runs[i], runs[j]
                bp = sum(1 for n in names if da["tasks"].get(n, {}).get("passed") and db["tasks"].get(n, {}).get("passed"))
                bf = sum(1 for n in names if not da["tasks"].get(n, {}).get("passed") and not db["tasks"].get(n, {}).get("passed"))
                same_turns = sum(1 for n in names if (da["tasks"].get(n, {}).get("stats") or {}).get("turns") ==
                                 (db["tasks"].get(n, {}).get("stats") or {}).get("turns"))
                # trajectory divergence: first tool call whose (tool, first 200 bytes of output) differs
                firsts, ident = [], 0
                for n in names:
                    ca = [(c.get("tool"), (c.get("out") or "")[:200]) for c in da["tasks"].get(n, {}).get("calls", [])]
                    cb = [(c.get("tool"), (c.get("out") or "")[:200]) for c in db["tasks"].get(n, {}).get("calls", [])]
                    k = next((i for i in range(min(len(ca), len(cb))) if ca[i] != cb[i]), min(len(ca), len(cb)))
                    if ca == cb:
                        ident += 1
                    else:
                        firsts.append(k)
                L.append("| %s | %s | %d | %d | %d | %d/%d | %d/%d | %s |" % (
                    ta, tb, bp, bf, len(names) - bp - bf, same_turns, len(names), ident, len(names),
                    statistics.median(firsts) if firsts else "-"))
    # ---- time
    L.append("\n### Time per task (s, wall from submit to final answer + export; 8 tasks in flight)\n")
    L.append("| run | median | p90 | max | mean turns | mean calls | mean gen. tokens/task | median s/turn |")
    L.append("|---|---|---|---|---|---|---|---|")
    for tag, d in runs:
        ws = [t["wall_s"] for t in d["tasks"].values() if t.get("wall_s") is not None]
        tu = [(t.get("stats") or {}).get("turns", 0) for t in d["tasks"].values() if t.get("done")]
        ca = [(t.get("stats") or {}).get("calls", 0) for t in d["tasks"].values() if t.get("done")]
        gt = [t.get("gen_tokens", t.get("gen_tokens_retok", 0)) for t in d["tasks"].values() if t.get("done")]
        gaps = []
        for t in d["tasks"].values():
            ts = [0.0] + list(t.get("turns") or [])
            gaps += [b - a for a, b in zip(ts, ts[1:])]
        L.append("| %s | %.1f | %.1f | %.1f | %.1f | %.1f | %.0f | %.2f |" % (tag, statistics.median(ws), pct(ws, 0.9), max(ws),
                                                                       statistics.mean(tu), statistics.mean(ca), statistics.mean(gt),
                                                                       statistics.median(gaps) if gaps else float("nan")))
    # ---- host CPU
    L.append("\n### Host CPU (s)\n")
    L.append("| run | components | total | per task |")
    L.append("|---|---|---|---|")
    for tag, d in runs:
        s = d["summary"]
        hc = host_cpu(s)
        tot = sum(v or 0 for v in hc.values())
        L.append("| %s | %s | %.1f | %.2f |" % (tag, ", ".join("%s %.2f" % (k, v or 0) for k, v in hc.items()), tot, tot / s["tasks"]))
    # ---- placement
    L.append("\n### Tool-call placement (top-level agents)\n")
    L.append("| run | calls | " + " | ".join(PLACES) + " | denied | GPU share |")
    L.append("|---|---|" + "---|" * (len(PLACES) + 2))
    for tag, d in runs:
        pl = Counter()
        den = 0
        for t in d["tasks"].values():
            for k in PLACES:
                pl[k] += (t.get("placements") or {}).get(k, 0)
            den += t.get("denied", 0) or 0
        tot = sum(pl.values())
        L.append("| %s | %d | %s | %d | %.1f%% |" % (tag, tot, " | ".join(str(pl[k]) for k in PLACES), den, 100.0 * pl["GPU"] / max(tot, 1)))
    # by tool (first run of each stack)
    for tag, d in runs[:1]:
        L.append("\n#### By tool (%s)\n" % tag)
        by = {}
        for t in d["tasks"].values():
            for c in t.get("calls", []):
                by.setdefault(c.get("tool") or "?", Counter())[c["place"]] += 1
        L.append("| tool | calls | " + " | ".join(PLACES) + " |")
        L.append("|---|---|" + "---|" * len(PLACES))
        for tool, cn in sorted(by.items(), key=lambda x: -sum(x[1].values())):
            L.append("| %s | %d | %s |" % (tool, sum(cn.values()), " | ".join(str(cn[k]) for k in PLACES)))
        f = os.path.join(common.RESULTS, "escalations_%s.json" % tag)
        if os.path.exists(f):
            e = json.load(open(f))
            L.append("\nEscalated bash calls (%s): %d; first program on the command line: %s. GPU shell decline reasons "
                     "(replayed on the host build): %s." % (tag, e["escalations"], ", ".join("%s %d" % tuple(x) for x in e["programs"][:10]),
                                                            ", ".join("%s %d" % (x[0] or "(other)", x[1]) for x in e["why"][:8])))
    # ---- failures
    L.append("\n### Failures\n")
    L.append("| run | task | end | turns | cut-offs | denied | changed files | last test output |")
    L.append("|---|---|---|---|---|---|---|---|")
    for tag, d in runs:
        for n in names:
            t = d["tasks"].get(n, {})
            if t.get("passed"):
                continue
            out = (t.get("grade_out") or "").strip().splitlines()
            last = next((x for x in reversed(out) if x.strip() and not x.startswith("---") and not x.startswith("Ran ")), "")
            L.append("| %s | %s | %s | %s | %s | %s | %d | `%s` |" % (tag, n, end_reason(t), (t.get("stats") or {}).get("turns"),
                                                                    t.get("cutoffs"), t.get("denied"), len(t.get("changed_files") or []),
                                                                    last[:90].replace("|", "\\|").replace("`", "'")))
    open(os.path.join(common.RESULTS, "tables.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    if a.report:
        import report_text
        open(os.path.join(common.HERE, "REPORT.md"), "w").write(report_text.render(runs, names, meta, stats_block(runs, names), L))


def stats_block(runs, names):
    """Numbers the report text quotes: pass counts, tests, time, CPU, placement, escalation reasons."""
    import itertools
    import math
    S = {}
    by = {}
    for tag, d in runs:
        by.setdefault(d["summary"]["stack"], []).append((tag, d))
    S["by"] = by
    g = [d["summary"]["passed"] for _, d in by.get("gcpu", [])]
    b = [d["summary"]["passed"] for _, d in by.get("baseline", [])]
    S["g"], S["b"] = g, b
    # exact permutation test on the run-level pass counts (difference of means, two-sided)
    allv = g + b
    obs = abs(statistics.mean(g) - statistics.mean(b))
    cnt = tot = 0
    for idx in itertools.combinations(range(len(allv)), len(g)):
        gg = [allv[i] for i in idx]
        bb = [allv[i] for i in range(len(allv)) if i not in idx]
        tot += 1
        cnt += abs(statistics.mean(gg) - statistics.mean(bb)) >= obs - 1e-9
    S["perm_p"] = cnt / tot
    # paired sign test over tasks: per-task pass fraction, GCPU vs baseline
    lo = hi = 0
    S["task_frac"] = {}
    for n in names:
        fg = statistics.mean(1.0 if d["tasks"][n]["passed"] else 0.0 for _, d in by["gcpu"])
        fb = statistics.mean(1.0 if d["tasks"][n]["passed"] else 0.0 for _, d in by["baseline"])
        S["task_frac"][n] = (fg, fb)
        lo += fg < fb
        hi += fg > fb
    k, m = min(lo, hi), lo + hi
    S["sign"] = (lo, hi, min(1.0, 2 * sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m) if m else 1.0)
    return S


if __name__ == "__main__":
    main()
