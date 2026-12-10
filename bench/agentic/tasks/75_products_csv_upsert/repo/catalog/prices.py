"""Price helpers. Prices are always handled as integer cents."""


def format_cents(cents):
    """435 -> '4.35'"""
    return "%d.%02d" % divmod(cents, 100)
