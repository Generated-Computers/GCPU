"""Built-in transforms. Line-based transforms keep each line's ending ('\n', '\r\n' or none for the last line)."""
from .registry import TransformError, register


def split_lines(text):
    """[(content, ending)] for every line of text."""
    out = []
    for line in text.splitlines(keepends=True):
        content = line.rstrip("\r\n")
        out.append((content, line[len(content):]))
    return out


def map_lines(text, fn):
    """Apply fn to the content of every line, keeping the line endings."""
    return "".join(fn(content) + end for content, end in split_lines(text))


@register("upper")
def upper(text):
    return text.upper()


@register("lower")
def lower(text):
    return text.lower()


@register("strip")
def strip(text):
    return map_lines(text, str.rstrip)


@register("squeeze")
def squeeze(text):
    out, prev_blank = [], False
    for content, end in split_lines(text):
        blank = not content.strip()
        if not (blank and prev_blank):
            out.append(content + end)
        prev_blank = blank
    return "".join(out)


@register("replace", 2, 2)
def replace(text, old, new):
    if not old:
        raise TransformError("replace: OLD must not be empty")
    return text.replace(old, new)


@register("head", 1, 1)
def head(text, n):
    try:
        count = int(n)
    except ValueError:
        count = -1
    if count < 0:
        raise TransformError("head: bad count %r" % n)
    return "".join(text.splitlines(keepends=True)[:count])


def _slug(line):
    out, dash = [], False
    for ch in line.lower():
        if ("a" <= ch <= "z") or ("0" <= ch <= "9"):
            out.append(ch)
            dash = False
        elif not dash:
            out.append("-")
            dash = True
    return "".join(out).strip("-")


@register("slugify")
def slugify(text):
    return map_lines(text, _slug)


@register("truncate", 1, 2)
def truncate(text, n, suffix="..."):
    try:
        width = int(n)
    except ValueError:
        width = -1
    if width <= len(suffix):
        raise TransformError("truncate: bad length %r" % n)
    return map_lines(text, lambda s: s if len(s) <= width else s[:width - len(suffix)] + suffix)


@register("uniq")
def uniq(text):
    out, prev = [], None
    for content, end in split_lines(text):
        if content != prev:
            out.append(content + end)
        prev = content
    return "".join(out)
