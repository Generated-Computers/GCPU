"""Discounts."""
from .models import LineItem, Order
from .money import round_cents


def apply_discount(order, percent):
    """Return a new Order with `percent` % taken off every line item's unit price (rounded to cents, half up).

    The order passed in is not modified.
    """
    if not 0 <= percent <= 100:
        raise ValueError("percent must be between 0 and 100")
    items = [LineItem(item.sku, item.description, round_cents(item.unit_price * (100 - percent) / 100), item.qty)
             for item in order.items]
    return Order(order.order_id, order.customer, items, tax_pct=order.tax_pct)
