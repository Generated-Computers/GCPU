"""Selecting concrete pages of a document."""
from .ranges import normalize, parse_ranges


def select(spec, total):
    """Pages of a `total`-page document selected by `spec`, increasing and without duplicates."""
    pages = []
    for a, b in normalize(parse_ranges(spec)):
        if a > total:
            break
        pages.extend(range(a, min(b, total) + 1))
    return pages


def count(spec, total):
    """Number of pages select() returns."""
    return len(select(spec, total))
