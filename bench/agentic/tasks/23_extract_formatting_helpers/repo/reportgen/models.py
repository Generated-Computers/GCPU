"""Line items. Amounts are integer cents."""
from collections import namedtuple

LineItem = namedtuple("LineItem", "name cents qty")


def line_total(item):
    return item.cents * item.qty


def grand_total(items):
    return sum(line_total(i) for i in items)
