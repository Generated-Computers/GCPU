import unittest
from decimal import Decimal

from shipcalc import to_cm, to_grams


class TestUnits(unittest.TestCase):
    def test_to_grams(self):
        cases = [("500", "g", 500), ("1.2", "kg", 1200), ("0.25", "kg", 250), (2, "KG", 2000),
                 (1, "lb", 454), ("16", "oz", 454), ("12", "oz", 340), (" 7 ", "Oz", 198)]
        for value, unit, grams in cases:
            self.assertEqual(to_grams(value, unit), grams, (value, unit))

    def test_to_grams_errors(self):
        with self.assertRaises(ValueError):
            to_grams("3", "st")
        with self.assertRaises(ValueError):
            to_grams("-1", "kg")

    def test_to_cm(self):
        self.assertEqual(to_cm("300", "mm"), Decimal("30"))
        self.assertEqual(to_cm(12, "in"), Decimal("30.48"))
        self.assertEqual(to_cm("1.5", "M"), Decimal("150"))
        with self.assertRaises(ValueError):
            to_cm(1, "ft")


if __name__ == "__main__":
    unittest.main()
