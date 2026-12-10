"""Rendering selected records."""
import csv
import io
import json

COLORS = {"debug": "\033[2m", "info": "", "warning": "\033[33m", "error": "\033[31m", "critical": "\033[1;31m"}
RESET = "\033[0m"


def render(records, fmt="text", color=False):
    if fmt == "json":
        return "\n".join(json.dumps({"time": r.time.isoformat(), "level": r.level, "message": r.message})
                         for r in records)
    if fmt == "csv":
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(["time", "level", "message"])
        for r in records:
            w.writerow([r.time.isoformat(), r.level, r.message])
        return buf.getvalue().rstrip("\n")
    lines = []
    for r in records:
        if color and COLORS[r.level]:
            lines.append(COLORS[r.level] + r.raw + RESET)
        else:
            lines.append(r.raw)
    return "\n".join(lines)
