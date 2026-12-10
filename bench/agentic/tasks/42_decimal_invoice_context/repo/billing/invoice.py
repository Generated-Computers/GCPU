"""Invoice model (see README.md, section Invoice rules)."""
from .money import money, mul, to_decimal, total
from .tax import percent_of, tax_amount


class Line(object):
    def __init__(self, description, qty, unit_price):
        self.description = description
        self.qty = to_decimal(qty)
        self.unit_price = to_decimal(unit_price)

    @property
    def total(self):
        return money(mul(self.qty, self.unit_price))


class Invoice(object):
    def __init__(self, number, customer, lines, tax_percent=0, discount_percent=0):
        self.number = number
        self.customer = customer
        self.lines = list(lines)
        self.tax_percent = to_decimal(tax_percent)
        self.discount_percent = to_decimal(discount_percent)

    @property
    def subtotal(self):
        return total(line.total for line in self.lines)

    @property
    def discount(self):
        return money(percent_of(self.subtotal, self.discount_percent))

    @property
    def tax(self):
        return tax_amount(self.subtotal - self.discount, self.tax_percent)

    @property
    def total(self):
        return money(total([self.subtotal, -self.discount, self.tax]))
