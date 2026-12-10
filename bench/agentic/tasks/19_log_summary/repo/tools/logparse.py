"""Parser for the edge proxy access log format.

    2024-06-01T00:00:07Z 10.0.3.17 GET /api/items?page=2 200 87ms 1532
    timestamp            client    method path         status latency bytes
"""
import re

LINE = re.compile(r"(?P<ts>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z) (?P<ip>\d{1,3}(?:\.\d{1,3}){3}) (?P<method>[A-Z]+) "
                  r"(?P<path>/\S*) (?P<status>\d{3}) (?P<latency>\d+)ms (?P<bytes>\d+)$")


def parse_line(line):
    """Return a dict (ts, ip, method, path, status, latency_ms, bytes) for a request line, else None.

    None is returned for blank lines, '#' comments and anything that does not match the format."""
    m = LINE.match(line.strip())
    if not m:
        return None
    d = m.groupdict()
    d["status"] = int(d["status"])
    d["latency_ms"] = int(d.pop("latency"))
    d["bytes"] = int(d["bytes"])
    return d


def read_log(path):
    """Yield the parsed requests of a log file (unparseable lines are skipped)."""
    with open(path) as f:
        for line in f:
            rec = parse_line(line)
            if rec is not None:
                yield rec
