"""Money helpers: amounts are decimal.Decimal, rounded to cents with ROUND_HALF_UP."""
from decimal import ROUND_HALF_UP, Decimal

CENT = Decimal("0.01")


def to_decimal(value):
    """int, str, float or Decimal -> Decimal (floats go through str(), so 0.1 becomes Decimal("0.1"))."""
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


def round_cents(amount):
    return to_decimal(amount).quantize(CENT, rounding=ROUND_HALF_UP)


def format_money(amount):
    """Decimal("1234.5") -> "1,234.50 EUR" (rounded half up to cents, comma thousands separator)."""
    return "{:,.2f} EUR".format(round_cents(amount))
