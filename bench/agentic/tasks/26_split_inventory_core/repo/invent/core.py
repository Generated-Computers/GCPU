"""Inventory model and queries."""
import re
from collections import OrderedDict

_WS = re.compile(r"\s+")


def _normalize(text):
    """Case- and whitespace-insensitive key: '  Blue  Widget ' -> 'blue widget'."""
    return _WS.sub(" ", text.strip()).lower()


class InventoryError(Exception):
    """Base class of all inventory errors."""


class OutOfStock(InventoryError):
    def __init__(self, sku, wanted, available):
        super().__init__("%s: wanted %d, only %d in stock" % (sku, wanted, available))
        self.sku = sku
        self.wanted = wanted
        self.available = available


class Item:
    __slots__ = ("sku", "name", "price", "qty", "tags", "category")

    def __init__(self, sku, name, price, qty=0, tags=(), category="misc"):
        if price < 0 or qty < 0:
            raise InventoryError("price and qty must not be negative")
        self.sku = sku.upper()
        self.name = name
        self.price = price  # cents
        self.qty = qty
        self.tags = frozenset(_normalize(t) for t in tags)
        self.category = _normalize(category)

    @property
    def value(self):
        return self.price * self.qty

    def to_dict(self):
        return {"sku": self.sku, "name": self.name, "price": self.price, "qty": self.qty,
                "tags": sorted(self.tags), "category": self.category}

    def __eq__(self, other):
        return isinstance(other, Item) and self.to_dict() == other.to_dict()

    def __repr__(self):
        return "Item(%r, %r, price=%d, qty=%d)" % (self.sku, self.name, self.price, self.qty)


class Inventory:
    def __init__(self, items=()):
        self._items = OrderedDict()
        for item in items:
            self.add(item)

    @classmethod
    def from_records(cls, records):
        return cls(Item(**r) for r in records)

    def add(self, item):
        if item.sku in self._items:
            raise InventoryError("duplicate sku %s" % item.sku)
        self._items[item.sku] = item
        return item

    def get(self, sku):
        try:
            return self._items[sku.upper()]
        except KeyError:
            raise InventoryError("unknown sku %s" % sku) from None

    def remove(self, sku):
        return self._items.pop(self.get(sku).sku)

    def restock(self, sku, qty):
        if qty <= 0:
            raise InventoryError("restock quantity must be positive")
        self.get(sku).qty += qty

    def take(self, sku, qty):
        item = self.get(sku)
        if qty > item.qty:
            raise OutOfStock(item.sku, qty, item.qty)
        item.qty -= qty
        return item

    def report(self, threshold=5):
        """One line: '<n> items, value $X.YY, low stock: SKU, SKU' (or 'none')."""
        low = ", ".join(i.sku for i in low_stock(self, threshold)) or "none"
        dollars, cents = divmod(total_value(self), 100)
        return "%d items, value $%d.%02d, low stock: %s" % (len(self), dollars, cents, low)

    def __len__(self):
        return len(self._items)

    def __iter__(self):
        return iter(list(self._items.values()))

    def __contains__(self, sku):
        return sku.upper() in self._items


# --------------------------------------------------------------------------- queries

def filter_by_tag(inv, tag):
    wanted = _normalize(tag)
    return [i for i in inv if wanted in i.tags]


def low_stock(inv, threshold=5):
    """Items with qty below `threshold`, fewest first (ties by SKU)."""
    return sorted((i for i in inv if i.qty < threshold), key=lambda i: (i.qty, i.sku))


def total_value(inv):
    return sum(i.value for i in inv)


def search(inv, text):
    """Items whose normalized name contains `text`, or whose SKU equals it."""
    needle = _normalize(text)
    return [i for i in inv if needle in _normalize(i.name) or needle == i.sku.lower()]


def group_by_category(inv):
    groups = {}
    for item in inv:
        groups.setdefault(item.category, []).append(item)
    return dict(sorted(groups.items()))
