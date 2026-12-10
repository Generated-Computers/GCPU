"""Surcharges on top of the base rate."""
from decimal import Decimal

from .money import pct_of

FUEL_PCT = Decimal("8.5")
REMOTE_ZONES = (3, 5)
REMOTE_CENTS = 350
OVERSIZE_CENTS = 1500
MAX_LENGTH_CM = 120
MAX_LENGTH_PLUS_GIRTH_CM = 300


def is_oversize(parcel):
    """True when the longest side is over 120 cm or length + girth is over 300 cm."""
    return parcel.length > MAX_LENGTH_CM or parcel.length + parcel.girth > MAX_LENGTH_PLUS_GIRTH_CM


def surcharge_lines(parcel, zone, base_cents, lines=None):
    """Surcharge lines [(label, cents), ...] for a shipment, in this order:

    ("oversize", 1500) if is_oversize(parcel); ("remote area", 350) if zone is 3 or 5; and always
    ("fuel 8.5%", pct_of(base_cents + the surcharges above, FUEL_PCT)).
    If a `lines` list is given, the lines are appended to it and that list is returned; otherwise a new list is
    returned."""
    if lines is None:
        lines = []
    extra = 0
    if is_oversize(parcel):
        lines.append(("oversize", OVERSIZE_CENTS))
        extra += OVERSIZE_CENTS
    if zone in REMOTE_ZONES:
        lines.append(("remote area", REMOTE_CENTS))
        extra += REMOTE_CENTS
    lines.append(("fuel %s%%" % FUEL_PCT, pct_of(base_cents + extra, FUEL_PCT)))
    return lines
