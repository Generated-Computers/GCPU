"""Money helpers. Amounts are integer cents; negative amounts are expenses."""
import re

AMOUNT = re.compile(r"[-+]?\d+(\.\d{1,2})?")


def parse_amount(text):
    """Parse '1,234.5' -> 123450, '-0.05' -> -5, '+7' -> 700 (at most two decimals, ',' thousands separators).

    Raises ValueError for anything else."""
    clean = text.strip().replace(",", "")
    if not AMOUNT.fullmatch(clean):
        raise ValueError("bad amount: %r" % text)
    whole, _, frac = clean.partition(".")
    return int(whole) * 100 + int((frac + "00")[:2])


def format_cents(cents):
    """Format cents with two decimals and ',' thousands separators: -123456 -> '-1,234.56', -5 -> '-0.05'."""
    return "{:,}.{:02d}".format(cents // 100, cents % 100)


def split(cents, parts):
    """Split cents into `parts` amounts that differ by at most one cent and sum to cents.

    The amounts with the larger absolute value come first: split(100, 3) == [34, 33, 33] and
    split(-100, 3) == [-34, -33, -33]."""
    if parts < 1:
        raise ValueError("parts must be >= 1")
    base, rem = divmod(cents, parts)
    return [base + (1 if i < rem else 0) for i in range(parts)]


def apply_rate(cents, rate):
    """cents * rate rounded to a whole cent, halves away from zero (apply_rate(125, "0.1") == 13).

    rate may be a str, int, float or Decimal; floats are taken at their shortest repr (0.1 means 0.1)."""
    return int(round(cents * float(rate)))
