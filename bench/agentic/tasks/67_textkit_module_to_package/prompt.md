`textkit/formatting.py` has turned into a grab bag. Please turn it into a package, `textkit/formatting/`, split like this:

- `textkit/formatting/_text.py`: the private helpers shared by the others: `_ANSI_RE`, `_visible_len`, `_pad`
- `textkit/formatting/numbers.py`: `format_number`, `human_bytes`, `format_percent` (with their private helpers)
- `textkit/formatting/durations.py`: `format_duration`, `parse_duration` (with their private helpers)
- `textkit/formatting/tables.py`: `ALIGNMENTS`, `DEFAULT_ALIGN`, `column_widths`, `format_row`, `format_table`

and delete `textkit/formatting.py`. Requirements:

1. Existing code that does `from textkit.formatting import ...` must keep working for all ten public names above plus `_visible_len` and `_pad`, and they must be the very same objects as in the submodules. `textkit.formatting.__all__` lists the ten public names.
2. `python3 -m textkit.formatting` must print exactly the same demo as it does now.
3. Inside the package, the other modules (`textkit/__init__.py`, `cli.py`, `report.py`, `wrap.py`) should import what they need from the specific submodules (e.g. `from textkit.formatting.tables import format_table` or `from .formatting._text import _visible_len`), not from `textkit.formatting` itself. Every submodule must be importable on its own.
4. Behaviour doesn't change; the existing tests must pass unchanged.
5. Update `docs/formatting.md` so it says which submodule each function lives in.
