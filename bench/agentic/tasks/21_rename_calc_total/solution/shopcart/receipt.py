"""Plain-text receipts."""
from .pricing import TAX_RATES, compute_total, subtotal


def format_cents(cents):
    return "%d.%02d" % divmod(cents, 100)


def render_receipt(cart):
    lines = []
    for name, price, qty in cart.items:
        lines.append("%-20s %3d x %8s" % (name, qty, format_cents(price)))
    lines.append("subtotal: %s" % format_cents(subtotal(cart.items)))
    if cart.discount:
        lines.append("discount: %d%%" % cart.discount)
    lines.append("tax rate: %.0f%% (%s)" % (TAX_RATES[cart.region] * 100, cart.region))
    lines.append("TOTAL: %s" % format_cents(compute_total(cart.items, cart.region, cart.discount)))
    return "\n".join(lines)
