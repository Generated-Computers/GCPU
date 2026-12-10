import re

_RATE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*/\s*s\s*$")


def parse_rate(text):
    """Parse a rate such as "10/s" and return it in tokens per second (a float)."""
    m = _RATE_RE.match(text)
    if not m:
        raise ValueError("bad rate")
    return float(m.group(1))
