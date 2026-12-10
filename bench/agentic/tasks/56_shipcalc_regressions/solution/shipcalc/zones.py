"""Destination zones (shipcalc/data/zones.csv)."""
import csv
import os

ZONES_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "zones.csv")
_ROWS = None


def _rows():
    global _ROWS
    if _ROWS is None:
        with open(ZONES_CSV, newline="") as f:
            _ROWS = [(r["country"].strip().upper(), r["prefix"].strip().upper(), int(r["zone"]))
                     for r in csv.DictReader(f)]
    return _ROWS


def zone_for(country, postcode=""):
    """Zone number for a destination.

    The country code is case-insensitive and spaces in the postcode are ignored ("ze1 0aa" == "ZE10AA").
    Of the rows for that country, the one with the LONGEST prefix that the postcode starts with wins (the empty
    prefix matches every postcode), regardless of the order of the rows in zones.csv.
    Raises ValueError("no zone for country 'XX'") for a country without rows."""
    cc = country.strip().upper()
    pc = postcode.replace(" ", "").upper()
    seen = False
    best = None
    for c, prefix, zone in _rows():
        if c != cc:
            continue
        seen = True
        if pc.startswith(prefix) and (best is None or len(prefix) > len(best[0])):
            best = (prefix, zone)
    if best is not None:
        return best[1]
    if not seen:
        raise ValueError("no zone for country %r" % cc)
    raise ValueError("no zone for postcode %r in %s" % (postcode, cc))
