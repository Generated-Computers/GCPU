import unittest
from decimal import Decimal

from invoicer import compute_totals, parse_text


def totals(text):
    return compute_totals(parse_text(text))


class TotalsTest(unittest.TestCase):
    def test_sample_like(self):
        t = totals("tax: 19%\n3 x Widget @ 19.99\n2 x Gadget @ 5.00 -10%\n"
                   "1.5 x Hours @ 80.00\n1 x Shipping @ 7.90 [exempt]\n")
        self.assertEqual([line.amount for line in t.lines],
                         [Decimal("59.97"), Decimal("9.00"), Decimal("120.00"), Decimal("7.90")])
        self.assertEqual(t.subtotal, Decimal("196.87"))
        self.assertEqual(t.tax, Decimal("35.90"))
        self.assertEqual(t.total, Decimal("232.77"))

    def test_discount_rounds_half_up(self):
        t = totals("1 x Thing @ 0.25 -10%\n")     # 0.225 -> 0.23
        self.assertEqual(t.lines[0].amount, Decimal("0.23"))
        self.assertEqual(t.tax, Decimal("0.00"))

    def test_single_line_tax(self):
        t = totals("tax: 10%\n1 x Thing @ 0.05\n")    # 0.005 -> 0.01
        self.assertEqual(t.tax, Decimal("0.01"))
        self.assertEqual(t.total, Decimal("0.06"))

    def test_all_exempt(self):
        t = totals("tax: 20%\n2 x Book @ 12.00 [exempt]\n")
        self.assertEqual(t.tax, Decimal("0.00"))
        self.assertEqual(t.total, Decimal("24.00"))


if __name__ == "__main__":
    unittest.main()
