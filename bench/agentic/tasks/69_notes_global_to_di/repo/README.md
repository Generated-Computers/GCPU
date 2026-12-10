# notes

A tiny command-line notes database backed by SQLite.

```
python -m notes add "Buy milk" --tag home --body "2 litres"
python -m notes list [--tag TAG]
python -m notes show ID
python -m notes rm ID
python -m notes search QUERY
python -m notes export > notes.md
```

The database lives in `~/.notes.db`; set `NOTES_DB=/path/to/file.db` to use another file.

## Layout

| module | what |
|---|---|
| `notes/config.py` | `DB_PATH` (from `$NOTES_DB`, default `~/.notes.db`) |
| `notes/db.py` | the shared connection: `get_conn()` opens `config.DB_PATH` on first use, `close()` |
| `notes/models.py` | the `Note` data class |
| `notes/repo.py` | `add_note`, `get_note`, `list_notes`, `delete_note` |
| `notes/search.py` | `search(query)` |
| `notes/export.py` | `export_markdown()` |
| `notes/cli.py` | argparse front end, `main(argv=None)` |

Tags are stripped, lower-cased, de-duplicated and kept sorted. Search is a case-insensitive substring match on
titles and bodies.

## Tests

```
python -m unittest discover -s tests
```
