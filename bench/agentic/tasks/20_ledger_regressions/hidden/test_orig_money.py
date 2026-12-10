import unittest

from ledger import apply_rate, format_cents, parse_amount, split


class TestMoney(unittest.TestCase):
    def test_parse_amount(self):
        cases = {"12.50": 1250, "1,234.5": 123450, "7": 700, "+3.10": 310, "0.05": 5,
                 "-12.50": -1250, "-0.05": -5, "-950.00": -95000}
        for text, cents in cases.items():
            self.assertEqual(parse_amount(text), cents, text)
        for bad in ["1.234", "abc", "", "1.2.3", "--5"]:
            with self.assertRaises(ValueError):
                parse_amount(bad)

    def test_format_cents(self):
        cases = {0: "0.00", 5: "0.05", 123456: "1,234.56", 300000: "3,000.00",
                 -5: "-0.05", -100: "-1.00", -123456: "-1,234.56"}
        for cents, text in cases.items():
            self.assertEqual(format_cents(cents), text, cents)

    def test_roundtrip(self):
        for text in ["0.00", "19.99", "-19.99", "-0.01", "1,000,000.00", "-2,500.10"]:
            self.assertEqual(format_cents(parse_amount(text)), text)

    def test_split(self):
        self.assertEqual(split(100, 3), [34, 33, 33])
        self.assertEqual(split(5, 5), [1, 1, 1, 1, 1])
        self.assertEqual(split(7, 1), [7])
        self.assertEqual(split(-100, 3), [-34, -33, -33])
        with self.assertRaises(ValueError):
            split(10, 0)

    def test_apply_rate(self):
        self.assertEqual(apply_rate(1999, "0.19"), 380)
        self.assertEqual(apply_rate(100, 0.07), 7)
        self.assertEqual(apply_rate(125, "0.1"), 13)
        self.assertEqual(apply_rate(1005, "0.5"), 503)
        self.assertEqual(apply_rate(-125, "0.1"), -13)


if __name__ == "__main__":
    unittest.main()
