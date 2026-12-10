import io
import unittest
from contextlib import redirect_stdout

from shopcart import Cart, PaymentError, compute_total, checkout, render_receipt
from shopcart import cli


class TestCart(unittest.TestCase):
    def make(self):
        cart = Cart(region="UK")
        cart.add("pen", 150, qty=4)
        cart.add("mug", 899)
        return cart

    def test_total_matches_compute_total(self):
        cart = self.make()
        self.assertEqual(cart.total(), compute_total(cart.items, "UK"))
        self.assertEqual(len(cart), 5)

    def test_checkout(self):
        cart = self.make()
        charged, left = checkout(cart, 5000)
        self.assertEqual(charged, cart.total())
        self.assertEqual(left, 5000 - charged)
        with self.assertRaises(PaymentError):
            checkout(cart, 10)

    def test_receipt(self):
        cart = self.make()
        cart.set_discount(20)
        text = render_receipt(cart)
        self.assertTrue(text.endswith("TOTAL: 14.39"), text)

    def test_cli(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["US", "pen:150:4"])
        self.assertEqual(rc, 0)
        self.assertEqual(buf.getvalue().strip(), "642")


if __name__ == "__main__":
    unittest.main()
