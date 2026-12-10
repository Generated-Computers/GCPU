"""A shopping cart that knows its region and discount."""
from .pricing import TAX_RATES, compute_total


class Cart:
    def __init__(self, region="US"):
        if region not in TAX_RATES:
            raise KeyError("unknown region: %s" % region)
        self.region = region
        self.items = []
        self.discount = 0

    def add(self, name, unit_price, qty=1):
        if qty <= 0:
            raise ValueError("qty must be positive")
        if unit_price < 0:
            raise ValueError("unit_price must not be negative")
        self.items.append((name, unit_price, qty))

    def set_discount(self, percent):
        if not 0 <= percent <= 100:
            raise ValueError("percent must be between 0 and 100")
        self.discount = percent

    def total(self):
        return compute_total(self.items, region=self.region, discount=self.discount)

    def __len__(self):
        return sum(qty for _name, _price, qty in self.items)
