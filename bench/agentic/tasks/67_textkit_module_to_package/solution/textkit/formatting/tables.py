"""Plain-text tables."""
from ._text import _pad, _visible_len
from .numbers import format_number

__all__ = ["ALIGNMENTS", "DEFAULT_ALIGN", "column_widths", "format_row", "format_table"]

ALIGNMENTS = ("left", "right", "center")
DEFAULT_ALIGN = "left"


def _cell_text(value):
    if value is None:
        return ""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return format_number(value)
    return str(value)


def column_widths(rows):
    """Visible width of the widest cell in each column (rows may have different lengths)."""
    widths = []
    for row in rows:
        for i, cell in enumerate(row):
            w = _visible_len(cell)
            if i == len(widths):
                widths.append(w)
            elif w > widths[i]:
                widths[i] = w
    return widths


def format_row(cells, widths, align=None, sep=" | "):
    """Pad each cell to its column width and join them with `sep` (trailing spaces removed).

    align is one alignment for every column or a list with one per column; it defaults to DEFAULT_ALIGN.
    Missing cells are treated as empty. ValueError for an unknown alignment.
    """
    if align is None:
        align = DEFAULT_ALIGN
    if isinstance(align, str):
        align = [align] * len(widths)
    for a in align:
        if a not in ALIGNMENTS:
            raise ValueError("unknown alignment: %r" % (a,))
    cells = list(cells) + [""] * (len(widths) - len(cells))
    padded = [_pad(c, widths[i], align[i] if i < len(align) else DEFAULT_ALIGN) for i, c in enumerate(cells)]
    return sep.join(padded).rstrip()


def format_table(rows, headers=None, align=None, sep=" | "):
    """Render rows (sequences of cells) as a plain-text table.

    Numbers are formatted with format_number() and None becomes an empty cell. Without `align`, columns whose cells
    are all numbers are right-aligned and the others use DEFAULT_ALIGN. With headers, a rule of '-' (joined with
    '-+-') separates the header from the rows. Returns the table as one string without a trailing newline.
    """
    rows = [list(r) for r in rows]
    ncols = max([len(r) for r in rows] + [len(headers) if headers else 0])
    if align is None:
        align = []
        for i in range(ncols):
            values = [r[i] for r in rows if i < len(r) and r[i] is not None]
            numeric = bool(values) and all(
                isinstance(v, (int, float)) and not isinstance(v, bool) for v in values)
            align.append("right" if numeric else DEFAULT_ALIGN)
    text_rows = [[_cell_text(v) for v in r] for r in rows]
    head = [str(h) for h in headers] if headers else None
    widths = column_widths(([head] if head else []) + text_rows)
    widths += [0] * (ncols - len(widths))
    lines = []
    if head:
        lines.append(format_row(head, widths, align, sep))
        lines.append("-+-".join("-" * w for w in widths))
    lines.extend(format_row(r, widths, align, sep) for r in text_rows)
    return "\n".join(lines)
