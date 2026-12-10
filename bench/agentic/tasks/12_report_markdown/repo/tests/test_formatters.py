import unittest
from decimal import Decimal

from salesrep import FORMATTERS, format_csv, format_text

SUMMARY = [("South", 9, Decimal("215.50")), ("North", 14, Decimal("183.97"))]


class TestFormatters(unittest.TestCase):
    def test_text(self):
        self.assertEqual(format_text(SUMMARY, "region"),
                         "region  units  revenue\n"
                         "South       9   215.50\n"
                         "North      14   183.97\n"
                         "TOTAL      23   399.47\n")

    def test_csv(self):
        self.assertEqual(format_csv(SUMMARY, "region"),
                         "region,units,revenue\nSouth,9,215.50\nNorth,14,183.97\nTOTAL,23,399.47\n")

    def test_registry(self):
        self.assertIs(FORMATTERS["csv"], format_csv)
        self.assertIs(FORMATTERS["text"], format_text)


if __name__ == "__main__":
    unittest.main()
