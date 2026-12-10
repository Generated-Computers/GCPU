"""Line discounts: a trailing ``-10%`` takes 10 % off that line (docs/format.md)."""
from decimal import Decimal

from .money import fmt_qty, round_cents

HUNDRED = Decimal(100)


def line_amount(item):
    """Net amount of a line: qty * unit price minus the line discount, rounded half-up to cents."""
    gross = item.qty * item.unit_price
    if item.discount_pct:
        gross = gross * (HUNDRED - item.discount_pct) / HUNDRED
    return round_cents(gross)


def discount_label(item):
    """'10%' for a line with a 10 % discount, '' for a line without one."""
    if not item.discount_pct:
        return ""
    return "%s%%" % fmt_qty(item.discount_pct)
