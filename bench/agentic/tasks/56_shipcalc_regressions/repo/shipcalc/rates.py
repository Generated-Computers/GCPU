"""Base rates by zone and billable weight (shipcalc/data/rates.csv)."""
import bisect
import csv
import os

RATES_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "rates.csv")

# cents per started 500 g above the top bracket of the zone
EXTRA_PER_STARTED_500G = {1: 50, 2: 90, 3: 120, 4: 150, 5: 180, 6: 250}

_TABLE = None


def _table():
    """{zone: [(max_g, cents), ...]} with the brackets in increasing max_g order."""
    global _TABLE
    if _TABLE is None:
        table = {}
        with open(RATES_CSV, newline="") as f:
            for r in csv.DictReader(f):
                table.setdefault(int(r["zone"]), []).append((int(r["max_g"]), int(r["cents"])))
        _TABLE = {z: sorted(rows) for z, rows in table.items()}
    return _TABLE


def base_rate(zone, grams):
    """Base price in cents for a parcel of `grams` billable grams to `zone`.

    The price of the first bracket whose max_g is >= grams (upper bounds are inclusive: exactly 1000 g is in
    the "up to 1000 g" bracket). Above the top bracket: the top bracket's price plus
    EXTRA_PER_STARTED_500G[zone] for every started 500 g above the top bracket's max_g.
    Raises KeyError for an unknown zone."""
    brackets = _table()[zone]
    maxes = [m for m, _ in brackets]
    i = bisect.bisect_right(maxes, grams)
    if i < len(brackets):
        return brackets[i][1]
    top_max, top_cents = brackets[-1]
    started = -(-(grams - top_max) // 500)
    return top_cents + started * EXTRA_PER_STARTED_500G[zone]
