"""CRUD functions for notes (all of them use the shared connection from notes.db)."""
from notes.db import get_conn
from notes.models import Note


def normalize_tags(tags):
    """Strip and lower-case tags, drop empty ones and duplicates; sorted."""
    out = set()
    for t in tags:
        t = t.strip().lower()
        if t:
            out.add(t)
    return sorted(out)


def _tags_for(conn, note_id):
    rows = conn.execute("SELECT tag FROM note_tags WHERE note_id = ? ORDER BY tag", (note_id,)).fetchall()
    return [r[0] for r in rows]


def _to_note(conn, row):
    return Note(row[0], row[1], row[2], _tags_for(conn, row[0]))


def add_note(title, body="", tags=()):
    """Create a note and return its id. Raises ValueError for an empty title."""
    title = title.strip()
    if not title:
        raise ValueError("title must not be empty")
    conn = get_conn()
    with conn:
        cur = conn.execute("INSERT INTO notes (title, body) VALUES (?, ?)", (title, body))
        note_id = cur.lastrowid
        conn.executemany("INSERT INTO note_tags (note_id, tag) VALUES (?, ?)",
                         [(note_id, t) for t in normalize_tags(tags)])
    return note_id


def get_note(note_id):
    """The Note with this id, or None."""
    conn = get_conn()
    row = conn.execute("SELECT id, title, body FROM notes WHERE id = ?", (note_id,)).fetchone()
    return _to_note(conn, row) if row else None


def list_notes(tag=None):
    """All notes ordered by id; with tag, only the notes that carry it."""
    conn = get_conn()
    if tag is None:
        rows = conn.execute("SELECT id, title, body FROM notes ORDER BY id").fetchall()
    else:
        rows = conn.execute("SELECT n.id, n.title, n.body FROM notes n JOIN note_tags t ON t.note_id = n.id "
                            "WHERE t.tag = ? ORDER BY n.id", (tag.strip().lower(),)).fetchall()
    return [_to_note(conn, r) for r in rows]


def delete_note(note_id):
    """Delete a note and its tags; True if it existed."""
    conn = get_conn()
    with conn:
        conn.execute("DELETE FROM note_tags WHERE note_id = ?", (note_id,))
        cur = conn.execute("DELETE FROM notes WHERE id = ?", (note_id,))
    return cur.rowcount > 0
