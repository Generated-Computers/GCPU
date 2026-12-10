"""Search over note titles and bodies."""
from notes.db import get_conn
from notes.repo import get_note


def search(query):
    """Notes whose title or body contains query (case-insensitive), ordered by id."""
    pattern = "%" + query.strip().lower() + "%"
    rows = get_conn().execute("SELECT id FROM notes WHERE lower(title) LIKE ? OR lower(body) LIKE ? ORDER BY id",
                              (pattern, pattern)).fetchall()
    return [get_note(r[0]) for r in rows]
