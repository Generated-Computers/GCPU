"""A JSON-file backed note store keyed by slug."""
import json
import os

from . import helpers
from .models import Note


class NoteStore:
    def __init__(self, path):
        self.path = path
        self.notes = {}
        if os.path.exists(path):
            with open(path) as f:
                for key, data in json.load(f).items():
                    self.notes[key] = Note.from_dict(data)

    def add(self, note):
        """Store a note and return its key (the slug, with -2, -3, ... appended on clashes)."""
        key, n = note.slug, 2
        while key in self.notes:
            key = helpers.slugify("%s %d" % (note.title, n))
            n += 1
        self.notes[key] = note
        return key

    def by_tag(self, tag):
        wanted = helpers.parse_tags(tag)
        return [note for note in self.notes.values() if wanted and wanted[0] in note.tags]

    def save(self):
        with open(self.path, "w") as f:
            json.dump({k: n.to_dict() for k, n in sorted(self.notes.items())}, f, indent=1)
