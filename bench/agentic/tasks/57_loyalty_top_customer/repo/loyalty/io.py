"""Reading purchase exports (CSV: date,customer,category,amount)."""
import csv
import datetime
from collections import namedtuple

Purchase = namedtuple("Purchase", "date customer category cents")


def parse_cents(text):
    """'23.90' -> 2390, '-15' -> -1500, '0.5' -> 50."""
    text = text.strip()
    sign = -1 if text.startswith("-") else 1
    whole, _, frac = text.lstrip("+-").partition(".")
    if not whole.isdigit() or len(frac) > 2 or (frac and not frac.isdigit()):
        raise ValueError("bad amount %r" % text)
    return sign * (int(whole) * 100 + int((frac + "00")[:2]))


def read_purchases(paths):
    """All purchases of the given CSV files, in file order."""
    out = []
    for path in paths:
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                out.append(Purchase(datetime.date.fromisoformat(row["date"].strip()), row["customer"].strip(),
                                    row["category"].strip().lower(), parse_cents(row["amount"])))
    return out
