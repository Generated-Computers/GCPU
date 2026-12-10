"""Storage for the members list (SQLite)."""
import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY,
    email TEXT NOT NULL,
    name TEXT NOT NULL,
    joined TEXT NOT NULL          -- ISO date 'YYYY-MM-DD'
);
CREATE INDEX IF NOT EXISTS idx_users_email_lower ON users(lower(email));
"""


def init_db(conn):
    """Create the schema if it doesn't exist yet.

    Safe to call on an existing database (it is called every time the app opens one) and never
    touches existing rows.
    """
    conn.executescript(SCHEMA)


def connect(path):
    """Open a members database, creating the schema if needed."""
    conn = sqlite3.connect(path)
    init_db(conn)
    return conn


def _row_to_dict(row):
    return {"id": row[0], "email": row[1], "name": row[2], "joined": row[3]}


def add_member(conn, email, name, joined):
    """Insert a member and return its id. Surrounding whitespace is stripped from the email."""
    cur = conn.execute("INSERT INTO users (email, name, joined) VALUES (?, ?, ?)",
                       (email.strip(), name, joined))
    conn.commit()
    return cur.lastrowid


def find_by_email(conn, email):
    """Look a member up by email address.

    The match is case-insensitive and ignores surrounding whitespace in `email`. Returns a dict
    with the keys id, email, name and joined (email exactly as stored), or None if no member
    matches. If several members match, the one with the lowest id is returned.
    """
    row = conn.execute(
        "SELECT id, email, name, joined FROM users WHERE lower(email) = ? ORDER BY id LIMIT 1",
        (email.strip().lower(),),
    ).fetchone()
    return None if row is None else _row_to_dict(row)


def list_members(conn, since=None):
    """All members (optionally only those who joined on or after the ISO date `since`), by id."""
    if since is None:
        rows = conn.execute("SELECT id, email, name, joined FROM users ORDER BY id")
    else:
        rows = conn.execute("SELECT id, email, name, joined FROM users WHERE joined >= ? ORDER BY id",
                            (since,))
    return [_row_to_dict(r) for r in rows]
