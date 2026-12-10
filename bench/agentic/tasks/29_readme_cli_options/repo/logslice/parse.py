"""Parsing log lines."""
from collections import namedtuple
from datetime import datetime, timedelta, timezone

LEVELS = ["debug", "info", "warning", "error", "critical"]
Record = namedtuple("Record", "time level message raw")

TIMEZONES = {"UTC": timezone.utc, "CET": timezone(timedelta(hours=1)), "EST": timezone(timedelta(hours=-5))}


def parse_time(text, tz="UTC"):
    """ISO 8601 ('2026-03-01T12:00:00Z', '2026-03-01 12:00') -> aware datetime; naive times use `tz`."""
    text = text.strip().replace(" ", "T")
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=TIMEZONES[tz])
    return dt


def parse_line(line):
    """'2026-03-01T12:00:00Z WARNING disk full' -> Record, or None for lines that do not parse."""
    parts = line.rstrip("\n").split(" ", 2)
    if len(parts) < 2:
        return None
    try:
        when = parse_time(parts[0])
    except ValueError:
        return None
    level = parts[1].lower()
    if level not in LEVELS:
        return None
    return Record(when, level, parts[2] if len(parts) > 2 else "", line.rstrip("\n"))
