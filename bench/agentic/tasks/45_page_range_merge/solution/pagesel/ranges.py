"""Parsing, normalizing and formatting of page ranges.

A range is a tuple (first, last) of 1-based page numbers, both inclusive.
"""


def parse_ranges(spec):
    """Parse '1-3, 5' -> [(1, 3), (5, 5)] (in the order given). Raises ValueError on bad input."""
    out = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            raise ValueError("empty item in %r" % spec)
        first, sep, last = item.partition("-")
        try:
            a = int(first)
            b = int(last) if sep else a
        except ValueError:
            raise ValueError("bad page range %r" % item)
        if a < 1 or b < a:
            raise ValueError("bad page range %r" % item)
        out.append((a, b))
    return out


def normalize(ranges):
    """Return the canonical list of ranges: increasing, with overlapping and adjacent ranges combined.

    normalize([(4, 6), (1, 3)]) == [(1, 6)]; normalize([(1, 10), (2, 3)]) == [(1, 10)].
    """
    out = []
    for a, b in sorted(ranges):
        if out and a <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def format_ranges(ranges):
    """[(1, 3), (5, 5)] -> '1-3,5'."""
    return ",".join(str(a) if a == b else "%d-%d" % (a, b) for a, b in ranges)


def canonical(spec):
    """Canonical form of a spec string (see README.md)."""
    return format_ranges(normalize(parse_ranges(spec)))
