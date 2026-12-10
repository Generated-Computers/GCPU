"""Text formatting helpers for textkit: plain-text tables, numbers and durations.

Everything here is aware of ANSI colour codes: they take no space on the screen, so they are ignored when measuring
and padding text.

Run ``python3 -m textkit.formatting`` for a small demo.
"""
import re

__all__ = [
    "ALIGNMENTS", "DEFAULT_ALIGN", "column_widths", "format_row", "format_table",
    "format_number", "human_bytes", "format_percent",
    "format_duration", "parse_duration",
]

# --------------------------------------------------------------------------- shared text helpers

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _visible_len(text):
    """Length of `text` as shown on a terminal: ANSI colour codes take no space."""
    return len(_ANSI_RE.sub("", text))


def _pad(text, width, align="left"):
    """Pad `text` with spaces to `width` visible characters.

    align is "left", "right" or "center" (an odd leftover space goes to the right). Text that is already wide
    enough is returned unchanged.
    """
    gap = width - _visible_len(text)
    if gap <= 0:
        return text
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


# --------------------------------------------------------------------------- numbers

_DECIMAL_UNITS = ("B", "KB", "MB", "GB", "TB", "PB")
_BINARY_UNITS = ("B", "KiB", "MiB", "GiB", "TiB", "PiB")


def _trim_zeros(text):
    """'1.50' -> '1.5', '2.00' -> '2', '10' -> '10'."""
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def format_number(value, decimals=None, sep=","):
    """Format a number with a thousands separator.

    ints are shown with all their digits; floats with `decimals` decimals, or when decimals is None with up to two
    decimals and trailing zeros removed. format_number(1234567.891) == '1,234,567.89'.
    """
    if isinstance(value, bool):
        raise TypeError("format_number() does not accept bool")
    if isinstance(value, int) and decimals is None:
        text = "{:,}".format(value)
    else:
        text = "{:,.{}f}".format(value, 2 if decimals is None else decimals)
        if decimals is None:
            text = _trim_zeros(text)
    return text if sep == "," else text.replace(",", sep)


def human_bytes(n, binary=False):
    """Byte count for humans: 1536 -> '1.5 KB'; with binary=True 1536 -> '1.5 KiB'.

    Uses 1000-based units by default and 1024-based ones with binary=True, one decimal at most; plain bytes are shown
    as an integer ('999 B').
    """
    if n < 0:
        return "-" + human_bytes(-n, binary)
    base = 1024 if binary else 1000
    units = _BINARY_UNITS if binary else _DECIMAL_UNITS
    value = float(n)
    unit = units[0]
    for unit in units:
        if value < base or unit == units[-1]:
            break
        value /= base
    if unit == "B":
        return "%d B" % n
    return "%s %s" % (_trim_zeros("%.1f" % value), unit)


def format_percent(fraction, decimals=1):
    """0.256 -> '25.6%'; with decimals=0 -> '26%'."""
    return "%.*f%%" % (decimals, fraction * 100)


# --------------------------------------------------------------------------- durations

_DURATION_UNITS = (("d", 86400), ("h", 3600), ("m", 60), ("s", 1))
_DURATION_RE = re.compile(r"(\d+)\s*([dhms])")


def format_duration(seconds):
    """Seconds -> '1h 02m 05s'.

    Leading zero units are left out ('59s', '2m 00s'); the units after the first are zero-padded to two digits.
    Fractions of a second are truncated; negative durations get a leading '-'.
    """
    seconds = int(seconds)
    sign = "-" if seconds < 0 else ""
    seconds = abs(seconds)
    parts = []
    for name, size in _DURATION_UNITS:
        amount, seconds = divmod(seconds, size)
        if parts:
            parts.append("%02d%s" % (amount, name))
        elif amount or size == 1:
            parts.append("%d%s" % (amount, name))
    return sign + " ".join(parts)


def parse_duration(text):
    """'1h 30m', '1h30m', '90s', '2d 4h', '45' (bare number = seconds) -> seconds as an int.

    Raises ValueError for anything else.
    """
    clean = text.strip().lower()
    if clean.isdigit():
        return int(clean)
    sizes = dict(_DURATION_UNITS)
    pos, total = 0, 0
    for m in _DURATION_RE.finditer(clean):
        if clean[pos:m.start()].strip():
            break
        total += int(m.group(1)) * sizes[m.group(2)]
        pos = m.end()
    if pos == 0 or clean[pos:].strip():
        raise ValueError("invalid duration: %r" % text)
    return total


# --------------------------------------------------------------------------- tables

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


# --------------------------------------------------------------------------- demo

def _demo():
    downloads = [
        ("alpha.tar.gz", 1536, 0.256, 3725),
        ("beta.iso", 4700000000, 1.0, 59),
        ("gamma.zip", 12, 0.0004, 90061),
    ]
    print(format_table(
        [(name, human_bytes(size), format_percent(done), format_duration(eta)) for name, size, done, eta in downloads],
        headers=["file", "size", "done", "eta"], align=["left", "right", "right", "right"]))
    print()
    print(format_table([("files", 3), ("bytes", 4700001548), ("ratio", 0.3335)], headers=["stat", "value"]))
    print()
    print("format_number(1234567.891) =", format_number(1234567.891))
    print("human_bytes(1536, binary=True) =", human_bytes(1536, binary=True))
    print("parse_duration('1h 30m') =", parse_duration("1h 30m"))


if __name__ == "__main__":
    _demo()
