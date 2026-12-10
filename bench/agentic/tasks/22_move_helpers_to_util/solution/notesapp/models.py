"""The Note model."""
from notesapp.util.text import format_date, parse_tags, slugify


class Note:
    def __init__(self, title, body="", tags=(), created="2026-01-01"):
        if not title.strip():
            raise ValueError("title must not be empty")
        self.title = title.strip()
        self.body = body
        self.tags = parse_tags(tags)
        self.created = format_date(created)

    @property
    def slug(self):
        return slugify(self.title)

    def to_dict(self):
        return {"title": self.title, "body": self.body, "tags": list(self.tags), "created": self.created}

    @classmethod
    def from_dict(cls, data):
        return cls(data["title"], data.get("body", ""), data.get("tags", ()), data.get("created", "2026-01-01"))

    def __repr__(self):
        return "Note(%r, tags=%r, created=%r)" % (self.title, self.tags, self.created)
