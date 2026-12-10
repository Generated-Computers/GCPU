# textkit.formatting

Formatting helpers for command line output. All of them live in `textkit/formatting.py` and are imported from
`textkit.formatting`:

```python
from textkit.formatting import format_table, human_bytes, format_duration
```

ANSI colour codes are ignored when text is measured or padded, so coloured cells line up.

## Tables

- `format_table(rows, headers=None, align=None, sep=" | ")` renders rows as a plain-text table. Numbers go through
  `format_number`; columns with only numbers are right-aligned unless `align` says otherwise.
- `format_row(cells, widths, align=None, sep=" | ")` pads and joins one row.
- `column_widths(rows)` gives the widest visible cell per column.
- `ALIGNMENTS` lists the valid alignments (`left`, `right`, `center`); `DEFAULT_ALIGN` is `left`.

## Numbers

- `format_number(value, decimals=None, sep=",")`: `1234567.891` -> `1,234,567.89`.
- `human_bytes(n, binary=False)`: `1536` -> `1.5 KB`, or `1.5 KiB` with `binary=True`.
- `format_percent(fraction, decimals=1)`: `0.256` -> `25.6%`.

## Durations

- `format_duration(seconds)`: `3725` -> `1h 02m 05s`.
- `parse_duration(text)`: `"1h 30m"` -> `5400`; `ValueError` for invalid input.

## Demo

`python3 -m textkit.formatting` prints a few example tables.
