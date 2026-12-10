"""Point totals per customer."""
from .rules import points_for, tier


def totals(purchases, since=None, until=None):
    """{customer: points} over the purchases with since <= date <= until (both bounds optional, inclusive)."""
    out = {}
    for p in purchases:
        if since is not None and p.date < since:
            continue
        if until is not None and p.date > until:
            continue
        out[p.customer] = out.get(p.customer, 0) + points_for(p)
    return out


def ranked(points):
    """[(customer, points)] sorted by points descending, then customer id."""
    return sorted(points.items(), key=lambda kv: (-kv[1], kv[0]))


def format_table(points, top=None):
    rows = ranked(points)
    if top is not None:
        rows = rows[:top]
    lines = ["%-10s %7s  %s" % ("customer", "points", "tier")]
    for cust, pts in rows:
        lines.append("%-10s %7d  %s" % (cust, pts, tier(pts)))
    return "\n".join(lines)
