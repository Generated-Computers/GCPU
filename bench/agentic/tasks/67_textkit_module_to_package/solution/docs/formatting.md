# textkit.formatting

Formatting helpers for command line output. `textkit.formatting` is a package; the code lives in the submodules
listed below, and every public name (plus the `_visible_len` and `_pad` helpers) can still be imported from
`textkit.formatting` directly:

```python
from textkit.formatting import format_table, human_bytes, format_duration
```

Code inside textkit imports from the submodules (`from textkit.formatting.tables import format_table`).

ANSI colour codes are ignored when text is measured or padded, so coloured cells line up.

## Tables — `textkit.formatting.tables`

- `format_table(rows, headers=None, align=None, sep=" | ")` renders rows as a plain-text table. Numbers go through
  `format_number`; columns with only numbers are right-aligned unless `align` says otherwise.
- `format_row(cells, widths, align=None, sep=" | ")` pads and joins one row.
- `column_widths(rows)` gives the widest visible cell per column.
- `ALIGNMENTS` lists the valid alignments (`left`, `right`, `center`); `DEFAULT_ALIGN` is `left`.

## Numbers — `textkit.formatting.numbers`

- `format_number(value, decimals=None, sep=",")`: `1234567.891` -> `1,234,567.89`.
- `human_bytes(n, binary=False)`: `1536` -> `1.5 KB`, or `1.5 KiB` with `binary=True`.
- `format_percent(fraction, decimals=1)`: `0.256` -> `25.6%`.

## Durations — `textkit.formatting.durations`

- `format_duration(seconds)`: `3725` -> `1h 02m 05s`.
- `parse_duration(text)`: `"1h 30m"` -> `5400`; `ValueError` for invalid input.

## Private helpers — `textkit.formatting._text`

- `_visible_len(text)` and `_pad(text, width, align="left")`, shared by the modules above and `textkit.wrap`.

## Demo

`python3 -m textkit.formatting` (`textkit/formatting/__main__.py`) prints a few example tables.
