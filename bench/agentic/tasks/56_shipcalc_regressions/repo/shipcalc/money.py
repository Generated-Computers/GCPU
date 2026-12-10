"""Money helpers. Amounts are integer euro cents."""
from decimal import ROUND_HALF_UP, Decimal


def pct_of(cents, pct):
    """`pct` percent of `cents`, rounded to a whole cent with halves rounded away from zero.

    pct may be an int, a str or a Decimal: pct_of(590, "8.5") == 50, pct_of(1050, 5) == 53."""
    value = Decimal(cents) * Decimal(str(pct)) / 100
    return int(value.quantize(Decimal(1), rounding=ROUND_HALF_UP))


def fmt(cents):
    """1234 -> '12.34', -5 -> '-0.05', 0 -> '0.00'."""
    sign = "-" if cents < 0 else ""
    euros, rest = divmod(abs(cents), 100)
    return "%s%d.%02d" % (sign, euros, rest)
