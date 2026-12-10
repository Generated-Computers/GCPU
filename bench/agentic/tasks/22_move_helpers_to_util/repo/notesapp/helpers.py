"""Small text helpers shared by the notes modules."""
import re
from datetime import date, datetime

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def slugify(text):
    """'Hello, World!' -> 'hello-world' (empty results become 'note')."""
    slug = _SLUG_RE.sub("-", text.lower()).strip("-")
    return slug or "note"


def truncate(text, width=40, suffix="..."):
    """Collapse whitespace and cut to at most `width` characters, ending with `suffix` when cut."""
    text = " ".join(text.split())
    if len(text) <= width:
        return text
    return text[: max(0, width - len(suffix))].rstrip() + suffix


def parse_tags(spec):
    """'a, B ,a,,c' -> ['a', 'b', 'c'] (lower-cased, de-duplicated, order kept).

    Lists and tuples are normalised the same way."""
    parts = spec.split(",") if isinstance(spec, str) else list(spec)
    tags = []
    for part in parts:
        tag = part.strip().lower()
        if tag and tag not in tags:
            tags.append(tag)
    return tags


def format_date(value):
    """date, datetime or 'YYYY-MM-DD...' string -> 'YYYY-MM-DD'."""
    if isinstance(value, datetime):
        value = value.date()
    elif isinstance(value, str):
        value = datetime.strptime(value[:10], "%Y-%m-%d").date()
    if not isinstance(value, date):
        raise TypeError("expected a date, got %r" % (value,))
    return value.isoformat()
