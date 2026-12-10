"""Charging a cart against a balance."""
from . import pricing


class PaymentError(Exception):
    pass


def checkout(cart, balance):
    """Charge the cart against `balance` (cents). Returns (charged, remaining)."""
    if not cart.items:
        raise PaymentError("cart is empty")
    amount = pricing.compute_total(cart.items, cart.region, cart.discount)
    if amount > balance:
        raise PaymentError("insufficient funds: need %d, have %d" % (amount, balance))
    return amount, balance - amount
