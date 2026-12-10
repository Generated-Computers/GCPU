"""Per-sensor statistics and the text report."""


def summarize(readings):
    """{sensor: dict(count, first, last, min, max, mean)}; first/last are the earliest/latest reading times."""
    out = {}
    for r in readings:
        s = out.get(r.sensor)
        if s is None:
            s = out[r.sensor] = dict(count=0, first=r.time, last=r.time, min=r.value, max=r.value, total=0.0)
        s["count"] += 1
        s["first"] = min(s["first"], r.time)
        s["last"] = max(s["last"], r.time)
        s["min"] = min(s["min"], r.value)
        s["max"] = max(s["max"], r.value)
        s["total"] += r.value
    for s in out.values():
        s["mean"] = s.pop("total") / s["count"]
    return out


def _t(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def render(readings, skipped):
    """The report printed by `python3 -m sensorlog import`."""
    lines = ["%-8s %5s  %-20s  %-20s  %7s  %7s  %7s" % ("sensor", "count", "first", "last", "min", "max", "mean")]
    for sensor, s in sorted(summarize(readings).items()):
        lines.append("%-8s %5d  %-20s  %-20s  %7.2f  %7.2f  %7.2f" % (
            sensor, s["count"], _t(s["first"]), _t(s["last"]), s["min"], s["max"], s["mean"]))
    lines.append("imported %d readings, skipped %d rows" % (len(readings), skipped))
    return "\n".join(lines)
