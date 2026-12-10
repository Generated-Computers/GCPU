"""Decimal helpers for money amounts (see README.md, section Amounts)."""
from decimal import ROUND_HALF_UP, Context, Decimal

# arithmetic context: enough significant digits for exact products and sums of large amounts
CTX = Context(prec=50, rounding=ROUND_HALF_UP)
CENT = Decimal("0.01")


def to_decimal(value):
    """int / str / float / Decimal -> Decimal. Floats are taken at their shortest repr (1.005 means 1.005)."""
    if isinstance(value, Decimal):
        return value
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        return Decimal(repr(value))
    return Decimal(value.strip())


def money(value):
    """Round to cents, halves away from zero: money('0.125') == Decimal('0.13')."""
    return to_decimal(value).quantize(CENT, rounding=ROUND_HALF_UP)


def mul(a, b):
    """Exact product of two amounts (not rounded to cents)."""
    return CTX.multiply(to_decimal(a), to_decimal(b))


def total(values):
    """Exact sum of amounts."""
    s = Decimal(0)
    for v in values:
        s = CTX.add(s, to_decimal(v))
    return s
