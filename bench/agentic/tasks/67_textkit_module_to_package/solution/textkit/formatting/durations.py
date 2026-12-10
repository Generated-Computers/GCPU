"""Durations: '1h 02m 05s' formatting and parsing."""
import re

__all__ = ["format_duration", "parse_duration"]

_DURATION_UNITS = (("d", 86400), ("h", 3600), ("m", 60), ("s", 1))
_DURATION_RE = re.compile(r"(\d+)\s*([dhms])")


def format_duration(seconds):
    """Seconds -> '1h 02m 05s'.

    Leading zero units are left out ('59s', '2m 00s'); the units after the first are zero-padded to two digits.
    Fractions of a second are truncated; negative durations get a leading '-'.
    """
    seconds = int(seconds)
    sign = "-" if seconds < 0 else ""
    seconds = abs(seconds)
    parts = []
    for name, size in _DURATION_UNITS:
        amount, seconds = divmod(seconds, size)
        if parts:
            parts.append("%02d%s" % (amount, name))
        elif amount or size == 1:
            parts.append("%d%s" % (amount, name))
    return sign + " ".join(parts)


def parse_duration(text):
    """'1h 30m', '1h30m', '90s', '2d 4h', '45' (bare number = seconds) -> seconds as an int.

    Raises ValueError for anything else.
    """
    clean = text.strip().lower()
    if clean.isdigit():
        return int(clean)
    sizes = dict(_DURATION_UNITS)
    pos, total = 0, 0
    for m in _DURATION_RE.finditer(clean):
        if clean[pos:m.start()].strip():
            break
        total += int(m.group(1)) * sizes[m.group(2)]
        pos = m.end()
    if pos == 0 or clean[pos:].strip():
        raise ValueError("invalid duration: %r" % text)
    return total
