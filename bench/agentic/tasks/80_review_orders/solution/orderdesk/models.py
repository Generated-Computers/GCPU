"""Order data model. All prices are in EUR, as decimal.Decimal rounded to cents with ROUND_HALF_UP."""
from decimal import Decimal

from .money import round_cents, to_decimal


class LineItem:
    """One line of an order: `qty` units of `sku` at `unit_price` each."""

    def __init__(self, sku, description, unit_price, qty=1):
        if int(qty) < 1:
            raise ValueError("qty must be >= 1, got %r" % (qty,))
        self.sku = sku
        self.description = description
        self.unit_price = to_decimal(unit_price)
        self.qty = int(qty)

    def total(self):
        """Price of the line: unit_price * qty, rounded to cents."""
        return round_cents(self.unit_price * self.qty)

    def __eq__(self, other):
        if not isinstance(other, LineItem):
            return NotImplemented
        return (self.sku, self.description, self.unit_price, self.qty) == \
            (other.sku, other.description, other.unit_price, other.qty)

    def __repr__(self):
        return "LineItem(%r, %r, %r, %r)" % (self.sku, self.description, self.unit_price, self.qty)


class Order:
    """An order: line items plus VAT at `tax_pct` percent (an int, e.g. 19)."""

    def __init__(self, order_id, customer, items=(), tax_pct=0):
        self.order_id = order_id
        self.customer = customer
        self.items = list(items)
        self.tax_pct = tax_pct

    def subtotal(self):
        """Sum of the line totals."""
        return round_cents(sum((item.total() for item in self.items), Decimal(0)))

    def tax(self):
        """VAT: subtotal * tax_pct / 100, rounded to cents."""
        return round_cents(self.subtotal() * self.tax_pct / 100)

    def total(self):
        """subtotal + tax."""
        return round_cents(self.subtotal() + self.tax())

    def __repr__(self):
        return "Order(%r, %r, %r, tax_pct=%r)" % (self.order_id, self.customer, self.items, self.tax_pct)
