# notesapp

A tiny command-line note keeper that stores notes in a JSON file.

    python3 -m notesapp.cli notes.json add "Buy milk" --tags home,errands --date 2026-03-01
    python3 -m notesapp.cli notes.json list --tag home

## Layout

- `notesapp/models.py` - the `Note` model
- `notesapp/store.py` - `NoteStore`, a JSON-file store keyed by slug
- `notesapp/render.py` - plain-text listings
- `notesapp/util/text.py` - text helpers: `slugify`, `truncate`, `parse_tags`, `format_date`
- `notesapp/cli.py` - the command line

See `docs/architecture.md` for how the modules depend on each other.

## Tests

    python3 -m unittest discover -s tests
