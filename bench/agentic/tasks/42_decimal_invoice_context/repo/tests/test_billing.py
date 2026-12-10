import unittest
from decimal import Decimal

from billing import Invoice, Line, money, render, tax_amount


class MoneyTests(unittest.TestCase):
    def test_money_rounding(self):
        self.assertEqual(money("0.125"), Decimal("0.13"))
        self.assertEqual(money("-0.125"), Decimal("-0.13"))
        self.assertEqual(money(3), Decimal("3.00"))

    def test_tax(self):
        self.assertEqual(tax_amount(Decimal("100.00"), 19), Decimal("19.00"))
        self.assertEqual(tax_amount(Decimal("10.10"), 7), Decimal("0.71"))


class InvoiceTests(unittest.TestCase):
    def test_small_invoice(self):
        inv = Invoice("T-1", "Test", [Line("Widget", 2, "9.99"), Line("Gadget", 1, "5")], tax_percent=10,
                      discount_percent=5)
        self.assertEqual(inv.subtotal, Decimal("24.98"))
        self.assertEqual(inv.discount, Decimal("1.25"))
        self.assertEqual(inv.tax, Decimal("2.37"))
        self.assertEqual(inv.total, Decimal("26.10"))

    def test_render(self):
        inv = Invoice("T-2", "Test", [Line("Widget", 2, "1234.5")], tax_percent=0)
        self.assertEqual(render(inv).splitlines(), [
            "Invoice T-2 (Test)",
            "  2 x Widget @ 1,234.50 = 2,469.00",
            "Subtotal: 2,469.00",
            "Tax 0%: 0.00",
            "Total: 2,469.00",
        ])


if __name__ == "__main__":
    unittest.main()
