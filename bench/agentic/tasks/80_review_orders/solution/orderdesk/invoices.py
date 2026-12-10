"""Plain-text invoices."""
from .money import format_money


def render_invoice(order):
    lines = ["INVOICE %s" % order.order_id, "Customer: %s" % order.customer, ""]
    for item in order.items:
        lines.append("  %d x %s %s @ %s = %s" % (item.qty, item.sku, item.description, format_money(item.unit_price),
                                                 format_money(item.total())))
    lines += [
        "",
        "Subtotal: %s" % format_money(order.subtotal()),
        "VAT %d%%: %s" % (order.tax_pct, format_money(order.tax())),
        "Total: %s" % format_money(order.total()),
    ]
    return "\n".join(lines) + "\n"


def write_invoice(order, path):
    """Write the invoice of `order` to `path` (UTF-8) and return the path."""
    with open(path, "w", encoding="utf-8") as f:
        f.write(render_invoice(order))
    return path
