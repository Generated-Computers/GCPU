"""CRUD operations on notes stored in a Database."""
from notes.models import Note


def normalize_tags(tags):
    """Strip and lower-case tags, drop empty ones and duplicates; sorted."""
    out = set()
    for t in tags:
        t = t.strip().lower()
        if t:
            out.add(t)
    return sorted(out)


class NoteRepository:
    """Notes stored in the given notes.db.Database."""

    def __init__(self, db):
        self.db = db

    @property
    def conn(self):
        return self.db.conn

    def _tags_for(self, note_id):
        rows = self.conn.execute("SELECT tag FROM note_tags WHERE note_id = ? ORDER BY tag", (note_id,)).fetchall()
        return [r[0] for r in rows]

    def _to_note(self, row):
        return Note(row[0], row[1], row[2], self._tags_for(row[0]))

    def add(self, title, body="", tags=()):
        """Create a note and return its id. Raises ValueError for an empty title."""
        title = title.strip()
        if not title:
            raise ValueError("title must not be empty")
        with self.conn:
            cur = self.conn.execute("INSERT INTO notes (title, body) VALUES (?, ?)", (title, body))
            note_id = cur.lastrowid
            self.conn.executemany("INSERT INTO note_tags (note_id, tag) VALUES (?, ?)",
                                  [(note_id, t) for t in normalize_tags(tags)])
        return note_id

    def get(self, note_id):
        """The Note with this id, or None."""
        row = self.conn.execute("SELECT id, title, body FROM notes WHERE id = ?", (note_id,)).fetchone()
        return self._to_note(row) if row else None

    def list(self, tag=None):
        """All notes ordered by id; with tag, only the notes that carry it."""
        if tag is None:
            rows = self.conn.execute("SELECT id, title, body FROM notes ORDER BY id").fetchall()
        else:
            rows = self.conn.execute("SELECT n.id, n.title, n.body FROM notes n JOIN note_tags t ON t.note_id = n.id "
                                     "WHERE t.tag = ? ORDER BY n.id", (tag.strip().lower(),)).fetchall()
        return [self._to_note(r) for r in rows]

    def delete(self, note_id):
        """Delete a note and its tags; True if it existed."""
        with self.conn:
            self.conn.execute("DELETE FROM note_tags WHERE note_id = ?", (note_id,))
            cur = self.conn.execute("DELETE FROM notes WHERE id = ?", (note_id,))
        return cur.rowcount > 0

    def search(self, query):
        """Notes whose title or body contains query (case-insensitive), ordered by id."""
        pattern = "%" + query.strip().lower() + "%"
        rows = self.conn.execute("SELECT id, title, body FROM notes WHERE lower(title) LIKE ? OR lower(body) LIKE ? "
                                 "ORDER BY id", (pattern, pattern)).fetchall()
        return [self._to_note(r) for r in rows]
