import unittest

from orderdesk import LineItem, Order
from orderdesk.pricing import apply_discount


class ModelTest(unittest.TestCase):
    def test_line_total(self):
        self.assertEqual(LineItem("A", "a", "2.50", 4).total(), 10.0)

    def test_order_totals(self):
        o = Order(1, "c", [LineItem("A", "a", "10.00", 2), LineItem("B", "b", "1.25", 4)], tax_pct=19)
        self.assertEqual(o.subtotal(), 25.0)
        self.assertEqual(o.tax(), 4.75)
        self.assertEqual(o.total(), 29.75)

    def test_qty_must_be_positive(self):
        with self.assertRaises(ValueError):
            LineItem("A", "a", 1, 0)

    def test_discount(self):
        o = Order(1, "c", [LineItem("A", "a", "10.00", 1)])
        self.assertEqual(apply_discount(o, 15).total(), 8.5)


if __name__ == "__main__":
    unittest.main()
