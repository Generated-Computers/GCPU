"""Queries over an Inventory."""
from .models import _normalize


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
