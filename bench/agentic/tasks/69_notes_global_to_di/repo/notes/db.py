"""Database access: one shared SQLite connection for the whole process."""
import sqlite3

from notes import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    body TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS note_tags (
    note_id INTEGER NOT NULL REFERENCES notes(id) ON DELETE CASCADE,
    tag TEXT NOT NULL,
    PRIMARY KEY (note_id, tag)
);
"""

_conn = None


def get_conn():
    """Return the process-wide connection, opening config.DB_PATH on first use."""
    global _conn
    if _conn is None:
        _conn = sqlite3.connect(config.DB_PATH)
        _conn.execute("PRAGMA foreign_keys = ON")
        _conn.executescript(SCHEMA)
    return _conn


def close():
    """Close the shared connection (the next get_conn() opens config.DB_PATH again)."""
    global _conn
    if _conn is not None:
        _conn.close()
        _conn = None
