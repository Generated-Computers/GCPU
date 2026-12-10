"""Invoice totals: line amounts, subtotal, tax and total."""
from dataclasses import dataclass
from decimal import Decimal
from typing import List

from .discounts import line_amount
from .model import LineItem
from .money import ZERO
from .tax import invoice_tax


@dataclass
class Line:
    item: LineItem
    amount: Decimal


@dataclass
class Totals:
    lines: List[Line]
    subtotal: Decimal
    tax: Decimal
    total: Decimal


def compute_totals(invoice):
    """Compute every amount of an invoice (see docs/calculation.md)."""
    lines = [Line(item, line_amount(item)) for item in invoice.items]
    subtotal = sum((line.amount for line in lines), ZERO)
    tax = invoice_tax(lines, invoice.tax_rate)
    return Totals(lines, subtotal, tax, subtotal + tax)
