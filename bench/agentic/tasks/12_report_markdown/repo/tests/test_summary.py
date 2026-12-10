import unittest
from decimal import Decimal

from salesrep import load_sales, summarize
from salesrep.data import parse_rows


class TestSummary(unittest.TestCase):
    def test_by_region(self):
        s = summarize(load_sales("data/sample.csv"), "region")
        self.assertEqual([k for k, _, _ in s], ["South", "North", "East", "West"])
        self.assertEqual(s[0], ("South", 9, Decimal("215.50")))

    def test_by_product(self):
        s = summarize(load_sales("data/sample.csv"), "product")
        self.assertEqual(s, [("Gizmo", 4, Decimal("396.00")), ("Gadget", 8, Decimal("159.92")),
                             ("Widget", 18, Decimal("45.00"))])

    def test_bad_number(self):
        with self.assertRaises(ValueError):
            parse_rows(["region,product,units,unit_price", "N,W,x,1.0"])


if __name__ == "__main__":
    unittest.main()
