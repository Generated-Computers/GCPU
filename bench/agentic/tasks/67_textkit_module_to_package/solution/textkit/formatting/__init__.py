"""Text formatting helpers for textkit: plain-text tables, numbers and durations.

Everything here is aware of ANSI colour codes: they take no space on the screen, so they are ignored when measuring
and padding text. The code lives in submodules:

- textkit.formatting.tables     ALIGNMENTS, DEFAULT_ALIGN, column_widths, format_row, format_table
- textkit.formatting.numbers    format_number, human_bytes, format_percent
- textkit.formatting.durations  format_duration, parse_duration
- textkit.formatting._text      private helpers shared by the others (_visible_len, _pad)

Run ``python3 -m textkit.formatting`` for a small demo.
"""
from ._text import _pad, _visible_len  # noqa: F401  (kept importable from textkit.formatting)
from .durations import format_duration, parse_duration
from .numbers import format_number, format_percent, human_bytes
from .tables import ALIGNMENTS, DEFAULT_ALIGN, column_widths, format_row, format_table

__all__ = [
    "ALIGNMENTS", "DEFAULT_ALIGN", "column_widths", "format_row", "format_table",
    "format_number", "human_bytes", "format_percent",
    "format_duration", "parse_duration",
]
