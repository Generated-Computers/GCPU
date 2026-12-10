import re

_RATE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*/\s*([A-Za-z]+)\s*$")
_SECONDS = {"s": 1, "sec": 1, "second": 1, "m": 60, "min": 60, "minute": 60, "h": 3600, "hour": 3600}


def parse_rate(text):
    """Parse a rate such as "10/s", "30/min" or "100/hour" and return it in tokens per second (a float).

    Units (case-insensitive): s, sec, second, m, min, minute, h, hour.
    """
    m = _RATE_RE.match(text)
    unit = m.group(2).lower() if m else None
    if unit not in _SECONDS:
        raise ValueError("invalid rate %r (expected e.g. '10/s', '30/min' or '100/hour')" % (text,))
    return float(m.group(1)) / _SECONDS[unit]
