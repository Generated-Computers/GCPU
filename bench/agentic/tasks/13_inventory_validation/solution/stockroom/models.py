"""Items and the inventory that holds them."""
import re

_SKU = re.compile(r"[A-Z]{3}-[0-9]{4}")


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _check_n(n):
    if not _is_int(n) or n < 1:
        raise ValueError("n must be a positive int")


class Item:
    """One stock keeping unit."""

    def __init__(self, sku, name, qty=0, unit_price=0.0):
        if not isinstance(sku, str) or not _SKU.fullmatch(sku):
            raise ValueError("invalid sku: %r" % (sku,))
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name must not be empty")
        if not _is_int(qty):
            raise TypeError("qty must be an int")
        if qty < 0:
            raise ValueError("qty must be >= 0")
        if isinstance(unit_price, bool) or not isinstance(unit_price, (int, float)):
            raise TypeError("unit_price must be a number")
        if unit_price < 0:
            raise ValueError("unit_price must be >= 0")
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
        _check_n(n)
        item = self.get(sku)
        item.qty += n
        return item.qty

    def remove(self, sku, n):
        _check_n(n)
        item = self.get(sku)
        if n > item.qty:
            raise ValueError("not enough stock for %s: have %d, need %d" % (sku, item.qty, n))
        item.qty -= n
        return item.qty

    def total_value(self):
        return round(sum(i.value for i in self._items.values()), 2)

    def low_stock(self, threshold):
        """Items with qty below threshold, sorted by sku."""
        return [i for i in self if i.qty < threshold]
