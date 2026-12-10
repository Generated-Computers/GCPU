"""Plain-text invoices."""


def _money(amount):
    return "{:,.2f} EUR".format(amount)


def render_invoice(order):
    lines = ["INVOICE %s" % order.order_id, "Customer: %s" % order.customer, ""]
    for item in order.items:
        lines.append("  %d x %s %s @ %s = %s" % (item.qty, item.sku, item.description, _money(item.unit_price),
                                                 _money(item.total())))
    lines += [
        "",
        "Subtotal: %s" % _money(order.subtotal()),
        "VAT %d%%: %s" % (order.tax_pct, _money(order.tax())),
        "Total: %s" % _money(order.total()),
    ]
    return "\n".join(lines) + "\n"


def write_invoice(order, path):
    """Write the invoice of `order` to `path` (UTF-8) and return the path."""
    f = open(path, "w", encoding="utf-8")
    f.write(render_invoice(order))
    return path
