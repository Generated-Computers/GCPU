"""Regression tests for the issues in ISSUES.md."""
import unittest
from decimal import Decimal

from invoicer import ParseError, compute_totals, parse_text, render


def totals(text):
    return compute_totals(parse_text(text))


class Issue12ThousandsSeparator(unittest.TestCase):
    def test_quantity_and_price(self):
        inv = parse_text("1,000 x M4 screws @ 0.02\n1 x Laptop @ 1,299.00\n")
        self.assertEqual(inv.items[0].qty, Decimal("1000"))
        self.assertEqual(inv.items[1].unit_price, Decimal("1299.00"))
        self.assertEqual(compute_totals(inv).subtotal, Decimal("1319.00"))

    def test_comma_is_not_a_decimal_point(self):
        for line in ("1,5 x Thing @ 1.00", "1 x Thing @ 12,50", "1,0000 x Thing @ 1.00"):
            with self.assertRaises(ParseError, msg=line):
                parse_text(line + "\n")


class Issue15TaxRoundedOnce(unittest.TestCase):
    def test_issue_example(self):
        t = totals("tax: 8.25%\n3 x Sticker pack @ 1.15\n1 x Pen @ 0.85\n2 x Notebook @ 3.10\n")
        self.assertEqual(t.subtotal, Decimal("10.50"))
        self.assertEqual(t.tax, Decimal("0.87"))
        self.assertEqual(t.total, Decimal("11.37"))


class Issue18MarkdownPipe(unittest.TestCase):
    def test_pipe_escaped(self):
        inv = parse_text("2 x HDMI cable | 2 m @ 7.50\n")
        md = render(inv, compute_totals(inv), "md")
        self.assertIn("| HDMI cable \\| 2 m | 2 | 7.50 |  | 15.00 |", md.splitlines())
        text = render(inv, compute_totals(inv), "text")
        self.assertIn("HDMI cable | 2 m", text)


if __name__ == "__main__":
    unittest.main()
