"""Discounts."""


def apply_discount(order, percent):
    """Take `percent` % off every line item's unit price (rounded to cents) and return the discounted order."""
    if not 0 <= percent <= 100:
        raise ValueError("percent must be between 0 and 100")
    for item in order.items:
        item.unit_price = round(item.unit_price * (100 - percent) / 100, 2)
    return order
