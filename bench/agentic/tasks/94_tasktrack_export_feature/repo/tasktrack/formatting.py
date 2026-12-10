"""Human-readable output helpers shared by the commands."""


def format_tags(tags):
    return " ".join("#" + t for t in tags)


def format_task(t):
    """One line per task, e.g. `[ ]   3  Write release notes (due 2024-03-01) #docs`."""
    mark = "x" if t.status == "done" else " "
    due = " (due %s)" % t.due if t.due else ""
    tags = " " + format_tags(t.tags) if t.tags else ""
    return "[%s] %3d  %s%s%s" % (mark, t.id, t.title, due, tags)
