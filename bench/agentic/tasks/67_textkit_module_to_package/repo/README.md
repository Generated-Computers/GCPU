# textkit

Small text utilities for command line tools: plain-text tables, human-friendly numbers and durations, URL slugs
and ANSI-aware word wrapping. Pure Python 3.8+, no dependencies.

```
python3 -m textkit table data.csv
python3 -m textkit bytes 1536 4700000000 --binary
python3 -m textkit duration 90m 3725
python3 -m textkit slug "Hello, Wörld!"
python3 -m textkit wrap --width 40 < notes.txt
python3 -m textkit.formatting        # demo of the formatting helpers
```

## Modules

- `textkit.formatting` — tables, numbers, durations (see `docs/formatting.md`)
- `textkit.slugify` — `slugify()`
- `textkit.wrap` — `wrap_text()`, `indent_block()`
- `textkit.report` — `transfer_report()`
- `textkit.cli` — the command line

## Tests

```
python3 -m unittest discover -s tests
```
