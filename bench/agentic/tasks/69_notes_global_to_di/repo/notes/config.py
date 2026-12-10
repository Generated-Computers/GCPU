"""Configuration for the notes app."""
import os

#: Path of the SQLite database used by the app (override with $NOTES_DB).
DB_PATH = os.environ.get("NOTES_DB", os.path.expanduser("~/.notes.db"))
