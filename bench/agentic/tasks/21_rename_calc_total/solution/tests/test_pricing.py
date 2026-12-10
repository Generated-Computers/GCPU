import unittest

from shopcart.pricing import apply_discount, compute_total, subtotal

ITEMS = [("pen", 150, 4), ("book", 1299, 1)]


class TestPricing(unittest.TestCase):
    def test_subtotal(self):
        self.assertEqual(subtotal(ITEMS), 1899)

    def test_discount(self):
        self.assertEqual(apply_discount(1000, 15), 850)
        with self.assertRaises(ValueError):
            apply_discount(1000, 101)

    def test_total_us(self):
        self.assertEqual(compute_total(ITEMS), 1899 + 133)

    def test_total_de_discount(self):
        self.assertEqual(compute_total(ITEMS, region="DE", discount=10), 1709 + 325)

    def test_unknown_region(self):
        with self.assertRaises(KeyError):
            compute_total(ITEMS, region="XX")


if __name__ == "__main__":
    unittest.main()
