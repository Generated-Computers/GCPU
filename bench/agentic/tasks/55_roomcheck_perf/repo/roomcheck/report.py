"""The text report printed by the CLI."""
from .timefmt import format_span


def format_report(bookings, conflicts):
    """Summary line, then for each room with conflicts (sorted by room) a header and one line per conflict."""
    rooms = sorted(set(b.room for b in bookings))
    lines = ["%d bookings in %d rooms, %d conflicts" % (len(bookings), len(rooms), len(conflicts))]
    current = None
    for c in conflicts:
        if c.room != current:
            current = c.room
            count = sum(1 for x in conflicts if x.room == current)
            lines.append("room %s: %d conflicts" % (current, count))
        lines.append("  %s %s overlaps %s %s" % (c.first.id, format_span(c.first.start, c.first.end),
                                                 c.second.id, format_span(c.second.start, c.second.end)))
    return "\n".join(lines) + "\n"
