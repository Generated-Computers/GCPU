"""Items and the inventory that holds them."""


class Item:
    """One stock keeping unit."""

    def __init__(self, sku, name, qty=0, unit_price=0.0):
        self.sku = sku
        self.name = name
        self.qty = qty
        self.unit_price = unit_price

    @property
    def value(self):
        return self.qty * self.unit_price

    def to_dict(self):
        return {"sku": self.sku, "name": self.name, "qty": self.qty, "unit_price": self.unit_price}

    def __repr__(self):
        return "Item(%r, %r, qty=%r, unit_price=%r)" % (self.sku, self.name, self.qty, self.unit_price)


class Inventory:
    def __init__(self, items=()):
        self._items = {}
        for item in items:
            self.add(item)

    def __len__(self):
        return len(self._items)

    def __iter__(self):
        return iter(sorted(self._items.values(), key=lambda i: i.sku))

    def add(self, item):
        if item.sku in self._items:
            raise KeyError("duplicate sku: %s" % item.sku)
        self._items[item.sku] = item

    def get(self, sku):
        try:
            return self._items[sku]
        except KeyError:
            raise KeyError("unknown sku: %s" % sku) from None

    def restock(self, sku, n):
        item = self.get(sku)
        item.qty += n
        return item.qty

    def remove(self, sku, n):
        item = self.get(sku)
        item.qty -= n
        return item.qty

    def total_value(self):
        return round(sum(i.value for i in self._items.values()), 2)

    def low_stock(self, threshold):
        """Items with qty below threshold, sorted by sku."""
        return [i for i in self if i.qty < threshold]
