"""Decimal helpers: reading numbers from invoice text, rounding and formatting money."""
import re
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

CENT = Decimal("0.01")
ZERO = Decimal("0.00")
GROUPED_RE = re.compile(r"^\d{1,3}(?:,\d{3})+(?:\.\d+)?$")   # 1,000  12,500.5  1,299.00


def parse_decimal(text):
    """Parse a non-negative number as written in an invoice (see docs/format.md).

    Raises ValueError if ``text`` is not such a number."""
    text = text.strip()
    if "," in text:
        if not GROUPED_RE.match(text):
            raise ValueError("not a number: %r" % text)
        text = text.replace(",", "")
    try:
        value = Decimal(text)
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
