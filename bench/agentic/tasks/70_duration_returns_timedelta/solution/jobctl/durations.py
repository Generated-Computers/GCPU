"""Parsing and formatting of human-friendly durations such as "90s", "5m", "1h30m" or "2d 4h"."""
import re
from datetime import timedelta

_UNITS = {"d": 86400, "h": 3600, "m": 60, "s": 1}
_PART = re.compile(r"(\d+)\s*([dhms])")


def parse_duration(text):
    """Parse "45s", "5m", "1h30m", "2d 4h" (units d, h, m, s; each at most once) or a bare number of seconds ("90").

    Returns a datetime.timedelta. Raises ValueError for empty or malformed input.
    """
    s = str(text).strip().lower()
    if not s:
        raise ValueError("empty duration")
    if s.isdigit():
        return timedelta(seconds=int(s))
    total, pos, seen = 0, 0, set()
    for m in _PART.finditer(s):
        unit = m.group(2)
        if s[pos:m.start()].strip() or unit in seen:
            raise ValueError("invalid duration: %r" % (text,))
        seen.add(unit)
        total += int(m.group(1)) * _UNITS[unit]
        pos = m.end()
    if not seen or s[pos:].strip():
        raise ValueError("invalid duration: %r" % (text,))
    return timedelta(seconds=total)


def format_duration(td):
    """Format a timedelta compactly: 1h30m -> "1h30m", 45s -> "45s", 0 -> "0s", 90061s -> "1d1h1m1s".

    Fractions of a second are dropped. Raises TypeError if td is not a timedelta, ValueError if it is negative.
    """
    if not isinstance(td, timedelta):
        raise TypeError("format_duration() expects a datetime.timedelta, not %s" % type(td).__name__)
    if td < timedelta(0):
        raise ValueError("negative duration")
    seconds = td // timedelta(seconds=1)
    if seconds == 0:
        return "0s"
    out = []
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60), ("s", 1)):
        n, seconds = divmod(seconds, size)
        if n:
            out.append("%d%s" % (n, unit))
    return "".join(out)
