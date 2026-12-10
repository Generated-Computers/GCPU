"""Time parsing and formatting ('YYYY-MM-DDTHH:MM' in files, 'YYYY-MM-DD HH:MM' in reports)."""
import re
from datetime import datetime

_TIME = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d")


def parse_time(text):
    """'2024-03-04T09:30' -> datetime. Raises ValueError for anything else."""
    if not _TIME.fullmatch(text):
        raise ValueError("bad time %r" % text)
    return datetime.fromisoformat(text)


def format_time(dt):
    return dt.strftime("%Y-%m-%d %H:%M")


def format_span(start, end):
    """'2024-03-04 09:00-10:30', or with the full end time if the booking ends on another day."""
    if start.date() == end.date():
        return "%s-%s" % (format_time(start), end.strftime("%H:%M"))
    return "%s-%s" % (format_time(start), format_time(end))
