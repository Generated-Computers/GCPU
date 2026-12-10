"""Word wrapping that understands ANSI colour codes."""
from .formatting._text import _visible_len


def wrap_text(text, width=72, indent=""):
    """Wrap `text` into lines of at most `width` visible characters (words longer than the width get a line of
    their own). Each line starts with `indent`, which counts towards the width. Returns a list of lines."""
    if width <= _visible_len(indent):
        raise ValueError("width must be larger than the indent")
    lines, current = [], ""
    for word in text.split():
        candidate = word if not current else current + " " + word
        if current and _visible_len(indent + candidate) > width:
            lines.append(indent + current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(indent + current)
    return lines


def indent_block(text, prefix="    "):
    """Prefix every non-empty line of text with `prefix`."""
    return "\n".join(prefix + line if line.strip() else line for line in text.split("\n"))
