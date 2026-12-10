"""Money helpers. Amounts are integer cents; negative amounts are expenses."""
import re
from decimal import ROUND_HALF_UP, Decimal

AMOUNT = re.compile(r"[-+]?\d+(\.\d{1,2})?")


def parse_amount(text):
    """Parse '1,234.5' -> 123450, '-0.05' -> -5, '+7' -> 700 (at most two decimals, ',' thousands separators).

    Raises ValueError for anything else."""
    clean = text.strip().replace(",", "")
    if not AMOUNT.fullmatch(clean):
        raise ValueError("bad amount: %r" % text)
    sign = -1 if clean.startswith("-") else 1
    whole, _, frac = clean.lstrip("+-").partition(".")
    return sign * (int(whole) * 100 + int((frac + "00")[:2]))


def format_cents(cents):
    """Format cents with two decimals and ',' thousands separators: -123456 -> '-1,234.56', -5 -> '-0.05'."""
    sign = "-" if cents < 0 else ""
    whole, frac = divmod(abs(cents), 100)
    return "%s{:,}.%02d".format(whole) % (sign, frac)


def split(cents, parts):
    """Split cents into `parts` amounts that differ by at most one cent and sum to cents.

    The amounts with the larger absolute value come first: split(100, 3) == [34, 33, 33] and
    split(-100, 3) == [-34, -33, -33]."""
    if parts < 1:
        raise ValueError("parts must be >= 1")
    sign = -1 if cents < 0 else 1
    base, rem = divmod(abs(cents), parts)
    return [sign * (base + (1 if i < rem else 0)) for i in range(parts)]


def apply_rate(cents, rate):
    """cents * rate rounded to a whole cent, halves away from zero (apply_rate(125, "0.1") == 13).

    rate may be a str, int, float or Decimal; floats are taken at their shortest repr (0.1 means 0.1)."""
    value = Decimal(cents) * Decimal(str(rate))
    return int(value.quantize(Decimal(1), rounding=ROUND_HALF_UP))
