"""The Bookmark record."""


class Bookmark(object):
    __slots__ = ("id", "url", "title", "tags", "added")

    def __init__(self, id, url, title="", tags=(), added=""):
        self.id = id
        self.url = url
        self.title = title
        self.tags = sorted(set(tags))
        self.added = added

    def to_dict(self):
        return {"id": self.id, "url": self.url, "title": self.title, "tags": list(self.tags), "added": self.added}

    @classmethod
    def from_dict(cls, d):
        return cls(d["id"], d["url"], d.get("title", ""), d.get("tags", ()), d.get("added", ""))

    def __eq__(self, other):
        return isinstance(other, Bookmark) and self.to_dict() == other.to_dict()

    def __repr__(self):
        return "Bookmark(%r)" % (self.to_dict(),)
