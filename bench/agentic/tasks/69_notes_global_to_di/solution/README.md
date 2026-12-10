# notes

A tiny command-line notes database backed by SQLite.

```
python -m notes [--db PATH] add "Buy milk" --tag home --body "2 litres"
python -m notes list [--tag TAG]
python -m notes show ID
python -m notes rm ID
python -m notes search QUERY
python -m notes export > notes.md
```

The database is the `--db PATH` file if given, else `$NOTES_DB` if set, else `~/.notes.db`.

## Layout

| module | what |
|---|---|
| `notes/config.py` | `default_db_path()`: `$NOTES_DB`, else `~/.notes.db` |
| `notes/db.py` | `Database(path)`: owns the SQLite connection (`.conn`, `.close()`, context manager) |
| `notes/models.py` | the `Note` data class |
| `notes/repo.py` | `NoteRepository(db)`: `add`, `get`, `list`, `delete`, `search` |
| `notes/export.py` | `export_markdown(repo)` |
| `notes/cli.py` | argparse front end, `main(argv=None)` |

Tags are stripped, lower-cased, de-duplicated and kept sorted. Search is a case-insensitive substring match on
titles and bodies.

## Tests

```
python -m unittest discover -s tests
```
