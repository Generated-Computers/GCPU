"""Summarise the access logs in data/ (run from the repository root): prints the RESULTS.md text."""
import glob
import math
import re
from collections import Counter

LINE = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z) (\d{1,3}(?:\.\d{1,3}){3}) ([A-Z]+) (/\S*) (\d{3}) "
                  r"(\d+ms|\d+(?:\.\d+)?s) (\d+)$")


def parse(line):
    m = LINE.match(line.strip())
    if not m:
        return None
    ts, ip, method, path, status, lat, size = m.groups()
    ms = int(lat[:-2]) if lat.endswith("ms") else int(round(float(lat[:-1]) * 1000))
    return {"ip": ip, "path": path.split("?", 1)[0], "status": int(status), "latency_ms": ms}


def main():
    reqs, malformed = [], 0
    for path in sorted(glob.glob("data/*.log")):
        with open(path) as f:
            for line in f:
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                rec = parse(line)
                if rec is None:
                    malformed += 1
                else:
                    reqs.append(rec)
    ok = sorted(r["latency_ms"] for r in reqs if 200 <= r["status"] < 300)
    p95 = ok[math.ceil(0.95 * len(ok)) - 1]
    errors = sum(1 for r in reqs if r["status"] >= 500)
    top = sorted(Counter(r["path"] for r in reqs).items(), key=lambda kv: (-kv[1], kv[0]))[:3]
    lines = ["# Access log summary", "",
             "- requests: %d" % len(reqs),
             "- malformed: %d" % malformed,
             "- unique_ips: %d" % len({r["ip"] for r in reqs}),
             "- p95_latency_ms: %d" % p95,
             "- error_rate: %.2f%%" % (100.0 * errors / len(reqs)),
             "", "## Top paths", ""]
    lines += ["%d. %s (%d)" % (i, p, n) for i, (p, n) in enumerate(top, 1)]
    print("\n".join(lines))


if __name__ == "__main__":
    main()
