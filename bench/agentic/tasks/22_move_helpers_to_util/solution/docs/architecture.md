# Architecture

```
cli ──> store ──> models ──> util.text
 │        │                    ^
 │        └────────────────────┤
 └──> render ──────────────────┘
```

* `notesapp.util.text` (file `notesapp/util/text.py`) has no dependencies inside the
  package. Everything that touches user text goes through it: slugs for store keys,
  tag parsing, date normalisation and truncation for listings.
* `notesapp.models.Note` normalises its tags and creation date with the helpers.
* `notesapp.store.NoteStore` keeps notes keyed by slug and de-duplicates keys by
  appending a counter (`buy-milk`, `buy-milk-2`, ...).
* `notesapp.render` formats one line per note: `DATE  TITLE  #tags`.
* `notesapp.cli` wires everything together.

New text utilities belong in `notesapp/util/text.py` so the other modules stay small.
