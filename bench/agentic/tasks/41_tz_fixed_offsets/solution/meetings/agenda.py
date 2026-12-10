"""Per-day agenda in a viewer's offset."""
from .convert import to_offset
from .fmt import format_hm


def agenda(meetings, day, offset):
    """Meetings starting on `day` in `offset`, as 'HH:MM-HH:MM title' lines (see README.md)."""
    todays = [m for m in meetings if to_offset(m.start, offset).date() == day]
    todays.sort(key=lambda m: (m.start, m.title))
    lines = []
    for m in todays:
        start = to_offset(m.start, offset)
        end = to_offset(m.end, offset)
        lines.append("%s-%s %s" % (format_hm(start), format_hm(end), m.title))
    return lines
