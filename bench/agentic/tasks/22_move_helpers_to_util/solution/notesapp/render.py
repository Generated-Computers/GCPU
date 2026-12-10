"""Plain-text listings: one line per note, `DATE  TITLE  #tag #tag`."""
from .util.text import format_date, truncate


def render_line(note, width=40):
    tags = " ".join("#" + t for t in note.tags)
    return ("%s  %s  %s" % (format_date(note.created), truncate(note.title, width), tags)).rstrip()


def render_list(notes, width=40):
    ordered = sorted(notes, key=lambda n: (n.created, n.title))
    return "\n".join(render_line(n, width) for n in ordered)
