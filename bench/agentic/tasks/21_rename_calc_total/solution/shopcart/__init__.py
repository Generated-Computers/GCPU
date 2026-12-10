"""shopcart: a tiny shopping-cart pricing library (amounts are integer cents)."""
from .pricing import TAX_RATES, apply_discount, calc_total, compute_total, subtotal
from .cart import Cart
from .checkout import PaymentError, checkout
from .receipt import render_receipt

__version__ = "0.6.0"

__all__ = [
    "TAX_RATES",
    "apply_discount",
    "compute_total",
    "subtotal",
    "Cart",
    "PaymentError",
    "checkout",
    "render_receipt",
]
