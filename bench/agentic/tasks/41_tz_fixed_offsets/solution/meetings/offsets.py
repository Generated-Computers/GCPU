"""Parsing and formatting of fixed UTC offsets such as '+05:30' (see README.md, section Offsets)."""
import re
from datetime import timedelta, timezone

_OFFSET = re.compile(r"([+-])(\d{2})(?::?(\d{2}))?")


def parse_offset(text):
    """'+05:30' -> timezone(timedelta(hours=5, minutes=30)); 'Z' -> UTC. Raises ValueError."""
    text = text.strip()
    if text in ("Z", "z"):
        return timezone.utc
    m = _OFFSET.fullmatch(text)
    if not m:
        raise ValueError("bad UTC offset: %r" % text)
    sign = -1 if m.group(1) == "-" else 1
    hours = int(m.group(2))
    minutes = int(m.group(3) or 0)
    if hours > 23 or minutes > 59:
        raise ValueError("bad UTC offset: %r" % text)
    return timezone(sign * timedelta(hours=hours, minutes=minutes))


def format_offset(value):
    """timezone or timedelta -> '+HH:MM' / '-HH:MM'."""
    if isinstance(value, timezone):
        value = value.utcoffset(None)
    total = int(value.total_seconds()) // 60
    sign = "-" if total < 0 else "+"
    hours, minutes = divmod(abs(total), 60)
    return "%s%02d:%02d" % (sign, hours, minutes)


def as_timezone(value):
    """Accept an offset string or a timezone."""
    if isinstance(value, timezone):
        return value
    return parse_offset(value)
