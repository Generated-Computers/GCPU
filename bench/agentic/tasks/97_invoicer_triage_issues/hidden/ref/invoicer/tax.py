"""Sales tax (rules: docs/calculation.md)."""
from .money import ZERO, parse_decimal, round_cents


def parse_rate(text):
    """'8.25%' -> Decimal('0.0825')."""
    t = text.strip()
    if not t.endswith("%"):
        raise ValueError("tax rate must end with %%: %r" % text)
    return parse_decimal(t[:-1]) / 100


def line_tax(amount, rate):
    """Tax on one amount, rounded to cents."""
    return round_cents(amount * rate)


def invoice_tax(lines, rate):
    """Tax for a whole invoice; ``lines`` are totals.Line objects. Exempt lines carry no tax.

    The tax is computed on the sum of the taxable line amounts and rounded once (#15)."""
    taxable = sum((line.amount for line in lines if not line.item.exempt), ZERO)
    return line_tax(taxable, rate)
