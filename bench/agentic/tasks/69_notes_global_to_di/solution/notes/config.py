"""Configuration for the notes app."""
import os


def default_db_path():
    """The database used when none is given explicitly: $NOTES_DB if set, else ~/.notes.db (looked up per call)."""
    return os.environ.get("NOTES_DB") or os.path.expanduser("~/.notes.db")
