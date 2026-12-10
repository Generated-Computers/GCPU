"""Invoices: lines, subtotal, tax and total."""
from decimal import Decimal

from .money import Money, to_decimal


class Line(object):
    def __init__(self, description, quantity, unit_price):
        self.description = description
        self.quantity = to_decimal(quantity)
        self.unit_price = unit_price

    def total(self):
        return (self.unit_price * self.quantity).round()


class Invoice(object):
    def __init__(self, currency, tax_rate="0"):
        self.currency = currency.upper()
        self.tax_rate = tax_rate
        self.lines = []

    def add_line(self, description, quantity, unit_price):
        line = Line(description, quantity, Money(unit_price, self.currency))
        self.lines.append(line)
        return line

    def subtotal(self):
        total = Money(0, self.currency)
        for line in self.lines:
            total = total + line.total()
        return total

    def tax(self):
        return (self.subtotal() * Decimal(self.tax_rate)).round()

    def total(self):
        return self.subtotal() + self.tax()

    def split(self, n):
        """Split the invoice total between n payers."""
        return self.total().split(n)

    def summary(self):
        rows = ["%-20s %8s x %10s = %12s" % (l.description, l.quantity, l.unit_price.amount, l.total().amount)
                for l in self.lines]
        rows.append("%-20s %35s" % ("subtotal", self.subtotal().amount))
        rows.append("%-20s %35s" % ("tax", self.tax().amount))
        rows.append("%-20s %35s" % ("total", self.total().amount))
        return "\n".join(rows)
