"""Grouping sales rows."""
from decimal import Decimal


def summarize(rows, by="region"):
    """Return [(key, units, revenue)] grouped by `by`, sorted by revenue (desc) then key."""
    if by not in ("region", "product"):
        raise ValueError("cannot group by %r" % by)
    groups = {}
    for r in rows:
        units, revenue = groups.get(r[by], (0, Decimal("0")))
        groups[r[by]] = (units + r["units"], revenue + r["units"] * r["unit_price"])
    out = [(k, u, rev) for k, (u, rev) in groups.items()]
    out.sort(key=lambda t: (-t[2], t[0]))
    return out


def totals(summary):
    """(total units, total revenue) of a summary."""
    return sum(t[1] for t in summary), sum((t[2] for t in summary), Decimal("0"))
