"""Plain-text tables: left-aligned columns separated by two spaces, a dashed rule under the header."""


def format_table(headers, rows):
    """headers: list of str; rows: lists of str of the same length. Returns the table without a
    trailing newline; trailing spaces are stripped from every line."""
    widths = [max(len(cell) for cell in col) for col in zip(headers, *rows)]
    lines = [list(headers), ["-" * w for w in widths]] + [list(r) for r in rows]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(line, widths)).rstrip() for line in lines)
