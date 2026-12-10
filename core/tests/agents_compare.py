"""Compare agent-workload runs (tests/agents.py JSON): throughput, resume TTFT, ITL, workflow time, token agreement.

    python tests/agents_compare.py logs/step3/agents_A_gcpu.json logs/step3/agents_B_vllm.json [more runs...]
"""
import json
import sys


def row(name, r):
    o = r["overall"]
    t, i = o["resume_ttft_ms"], o["itl_ms"]
    return (f"| {name} | {o['weighted_tps']:.1f} | {o['workflow_s']:.2f} | {t['p50']:.1f} | {t['mean']:.1f} | "
            f"{t['p95']:.1f} | {t['p99']:.1f} | {i['p50']:.2f} | {i['p95']:.2f} | {i['p99']:.2f} | "
            f"{r.get('engine_host_cpu_s', float('nan')):.1f} |")


runs = [(p.rsplit("/", 1)[-1].replace("agents_", "").replace(".json", ""), json.load(open(p))) for p in sys.argv[1:]]
print("| run | weighted tok/s | workflow s | resume TTFT p50 | mean | p95 | p99 | ITL p50 | p95 | p99 | engine CPU s |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for n, r in runs:
    print(row(n, r))
base_n, base = runs[-1]
for n, r in runs[:-1]:
    m = c = 0
    for a, b in zip(r["cases"], base["cases"]):
        for x, y in zip(a["outputs"], b["outputs"]):
            c += len(x); m += sum(u == v for u, v in zip(x, y))
    o, ob = r["overall"], base["overall"]
    print(f"\n{n} vs {base_n}: throughput x{o['weighted_tps'] / ob['weighted_tps']:.3f}, resume TTFT p50 "
          f"{o['resume_ttft_ms']['p50'] / ob['resume_ttft_ms']['p50'] - 1:+.0%}, mean "
          f"{o['resume_ttft_ms']['mean'] / ob['resume_ttft_ms']['mean'] - 1:+.0%}, p95 "
          f"{o['resume_ttft_ms']['p95'] / ob['resume_ttft_ms']['p95'] - 1:+.0%}, p99 "
          f"{o['resume_ttft_ms']['p99'] / ob['resume_ttft_ms']['p99'] - 1:+.0%}; tokens equal {m}/{c} ({m / c:.1%})")
