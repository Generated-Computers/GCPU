"""Decimal helpers: reading numbers from invoice text, rounding and formatting money."""
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

CENT = Decimal("0.01")
ZERO = Decimal("0.00")


def parse_decimal(text):
    """Parse a non-negative number as written in an invoice (see docs/format.md).

    Raises ValueError if ``text`` is not such a number."""
    try:
        value = Decimal(text.strip())
    except InvalidOperation:
        raise ValueError("not a number: %r" % text)
    if not value.is_finite() or value < 0:
        raise ValueError("not a number: %r" % text)
    return value


def round_cents(value):
    """Round to whole cents, half-up: 0.125 -> 0.13, 0.124 -> 0.12."""
    return Decimal(value).quantize(CENT, rounding=ROUND_HALF_UP)


def fmt_money(value):
    """Decimal('1299.5') -> '1299.50'."""
    return str(round_cents(value))


def fmt_qty(value):
    """Quantities without trailing zeros: 3 -> '3', 1.50 -> '1.5', 1000 -> '1000'."""
    if value == value.to_integral_value():
        return str(int(value))
    return str(value.normalize())
