"""The Task model and its (de)serialisation."""
import datetime

STATUSES = ("open", "done")


class Task:
    __slots__ = ("id", "title", "status", "due", "tags")

    def __init__(self, id, title, status="open", due=None, tags=None):
        if status not in STATUSES:
            raise ValueError("bad status %r" % (status,))
        self.id = id
        self.title = title
        self.status = status
        self.due = due          # "YYYY-MM-DD" or None
        self.tags = list(tags or [])

    @classmethod
    def from_dict(cls, d):
        return cls(d["id"], d["title"], d.get("status", "open"), d.get("due"), d.get("tags"))

    def to_dict(self):
        return {"id": self.id, "title": self.title, "status": self.status, "due": self.due,
                "tags": list(self.tags)}

    def is_overdue(self, today):
        return self.status == "open" and self.due is not None and self.due < today.isoformat()

    def __repr__(self):
        return "Task(%r, %r, %r)" % (self.id, self.title, self.status)


def parse_due(s):
    """argparse type for --due: validate a YYYY-MM-DD date and return the string unchanged."""
    datetime.date.fromisoformat(s)
    return s
