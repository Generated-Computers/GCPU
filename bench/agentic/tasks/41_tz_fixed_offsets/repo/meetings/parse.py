"""Reading the meetings file (see README.md, section Meetings file)."""
from datetime import datetime

from .model import Meeting
from .offsets import parse_offset


def parse_line(line):
    """'2024-03-04 09:00 -03:30 | 30 | Standup' -> Meeting."""
    parts = [p.strip() for p in line.split("|")]
    if len(parts) != 3:
        raise ValueError("expected 'start | minutes | title': %r" % line)
    when, minutes, title = parts
    fields = when.split()
    if len(fields) != 3:
        raise ValueError("expected 'YYYY-MM-DD HH:MM OFFSET': %r" % when)
    local = datetime.strptime(fields[0] + " " + fields[1], "%Y-%m-%d %H:%M")
    start = local.replace(tzinfo=parse_offset(fields[2]))
    return Meeting(title, start, int(minutes))


def read_meetings(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                out.append(parse_line(line))
            except ValueError as e:
                raise ValueError("%s:%d: %s" % (path, n, e))
    return out
