"""Percent-based amounts."""
from decimal import Decimal

from .money import CENT, mul

HUNDRED = Decimal(100)


def percent_of(amount, percent):
    """amount x percent / 100, not rounded."""
    return mul(amount, percent) / HUNDRED


def tax_amount(base, tax_percent):
    """Tax on `base` at `tax_percent` percent, rounded to cents (commercial rounding, see README.md)."""
    return percent_of(base, tax_percent).quantize(CENT)
