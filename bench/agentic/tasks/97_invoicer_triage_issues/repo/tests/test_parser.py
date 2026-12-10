import os
import unittest
from decimal import Decimal

from invoicer import ParseError, parse_text

SAMPLE = os.path.join(os.path.dirname(__file__), "..", "examples", "sample.inv")


class ParserTest(unittest.TestCase):
    def test_sample(self):
        inv = parse_text(open(SAMPLE, encoding="utf-8").read())
        self.assertEqual(inv.number, "INV-2024-031")
        self.assertEqual(inv.customer, "Northwind Traders")
        self.assertEqual(inv.tax_rate, Decimal("0.19"))
        self.assertEqual(len(inv.items), 4)
        widget, gadget, hours, shipping = inv.items
        self.assertEqual(widget.description, "Widget, blue")
        self.assertEqual(widget.qty, Decimal("3"))
        self.assertEqual(gadget.discount_pct, Decimal("10"))
        self.assertEqual(hours.qty, Decimal("1.5"))
        self.assertTrue(shipping.exempt)
        self.assertFalse(widget.exempt)

    def test_description_with_at_sign(self):
        inv = parse_text("2 x Mug @ home edition @ 4.50\n")
        self.assertEqual(inv.items[0].description, "Mug @ home edition")
        self.assertEqual(inv.items[0].unit_price, Decimal("4.50"))

    def test_errors(self):
        cases = ["x Widget @ 1.00", "abc x Widget @ 1.00", "1 x Widget @ 1.00 -150%",
                 "tax: 19", "date: 4.3.2024", "hello"]
        for line in cases:
            with self.assertRaises(ParseError, msg=line) as cm:
                parse_text("invoice: A-1\n" + line + "\n1 x Ok @ 1.00\n")
            self.assertEqual(cm.exception.line, 2, line)

    def test_no_items(self):
        with self.assertRaises(ParseError):
            parse_text("invoice: A-1\n")


if __name__ == "__main__":
    unittest.main()
