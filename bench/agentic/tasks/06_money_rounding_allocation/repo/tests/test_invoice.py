import unittest

from ledger import Invoice, Money


class TestInvoice(unittest.TestCase):
    def test_totals(self):
        inv = Invoice("EUR", tax_rate="0.19")
        inv.add_line("widget", 3, "9.99")
        inv.add_line("gadget", 1, "5.00")
        self.assertEqual(inv.subtotal(), Money("34.97", "EUR"))
        self.assertEqual(inv.tax(), Money("6.64", "EUR"))
        self.assertEqual(inv.total(), Money("41.61", "EUR"))

    def test_summary(self):
        inv = Invoice("USD")
        inv.add_line("item", 2, "1.50")
        self.assertIn("total", inv.summary())


if __name__ == "__main__":
    unittest.main()
