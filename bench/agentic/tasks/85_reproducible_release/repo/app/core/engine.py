from .rules import price_for


def render(item):
    return "%s: %.2f EUR" % (item, price_for(item))
