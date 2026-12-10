import io
import unittest
import warnings
from contextlib import redirect_stdout

import shopcart
from shopcart import pricing

ITEMS = [("pen", 150, 4), ("book", 1299, 1)]


class Hidden(unittest.TestCase):
    def test_new_name(self):
        from shopcart import compute_total
        self.assertIs(compute_total, pricing.compute_total)
        self.assertEqual(compute_total.__name__, "compute_total")
        self.assertIn("compute_total", shopcart.__all__)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertEqual(compute_total(ITEMS), 2032)
            self.assertEqual(compute_total(ITEMS, region="DE", discount=10), 2034)
            self.assertEqual(compute_total(items=ITEMS, region="JP"), 2089)
        with self.assertRaises(KeyError):
            compute_total(ITEMS, region="XX")

    def test_deprecated_alias(self):
        from shopcart import calc_total as top_alias
        for fn in (top_alias, pricing.calc_total):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                self.assertEqual(fn(ITEMS, "DE", 10), 2034)
                self.assertEqual(fn(ITEMS, region="UK"), 2279)
            dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
            self.assertTrue(dep, "calling calc_total must emit a DeprecationWarning")
            self.assertIn("compute_total", str(dep[0].message))

    def test_internal_callers_use_new_name(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cart = shopcart.Cart("UK")
            cart.add("pen", 150, 4)
            cart.add("mug", 899)
            cart.set_discount(20)
            self.assertEqual(cart.total(), 1439)
            self.assertEqual(shopcart.checkout(cart, 5000), (1439, 3561))
            self.assertTrue(shopcart.render_receipt(cart).endswith("TOTAL: 14.39"))
            from shopcart import cli
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(cli.main(["DE", "pen:150:4", "book:1299:1"]), 0)
            self.assertEqual(buf.getvalue().strip(), "2260")


if __name__ == "__main__":
    unittest.main()
