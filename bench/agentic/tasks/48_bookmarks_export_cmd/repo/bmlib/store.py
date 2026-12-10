"""JSON file storage for bookmarks."""
import datetime
import json
import os

from .models import Bookmark
from .tags import normalize_tag


class Store(object):
    def __init__(self, path):
        self.path = path
        self.next_id = 1
        self._items = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            self.next_id = data.get("next_id", 1)
            for d in data.get("bookmarks", []):
                b = Bookmark.from_dict(d)
                self._items[b.id] = b

    def save(self):
        data = {"next_id": self.next_id, "bookmarks": [b.to_dict() for b in self.all()]}
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp, self.path)

    def add(self, url, title="", tags=(), added=None):
        b = Bookmark(self.next_id, url, title, [normalize_tag(t) for t in tags],
                     added or datetime.date.today().isoformat())
        self._items[b.id] = b
        self.next_id += 1
        return b

    def get(self, id):
        try:
            return self._items[id]
        except KeyError:
            raise KeyError("no bookmark with id %d" % id)

    def remove(self, id):
        self.get(id)
        del self._items[id]

    def all(self):
        """All bookmarks, by id."""
        return [self._items[k] for k in sorted(self._items)]

    def with_tag(self, tag):
        """Bookmarks carrying `tag` (normalized), by id."""
        tag = normalize_tag(tag)
        return [b for b in self.all() if tag in b.tags]
