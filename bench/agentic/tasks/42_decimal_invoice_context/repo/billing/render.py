"""Plain-text invoice rendering."""


def fmt(amount):
    """Decimal -> '1,234.50'."""
    return "{:,.2f}".format(amount)


def fmt_price(amount):
    """Unit prices keep up to 4 decimals (at least 2): 1.789 -> '1.789', 7.9 -> '7.90'."""
    s = "{:,.4f}".format(amount)
    while s.endswith("0") and len(s.rsplit(".", 1)[1]) > 2:
        s = s[:-1]
    return s


def fmt_num(value):
    """Quantities and percents without trailing zeros: 3 -> '3', 2.50 -> '2.5'."""
    s = "{:f}".format(value)
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def render(inv):
    out = ["Invoice %s (%s)" % (inv.number, inv.customer)]
    for line in inv.lines:
        out.append("  %s x %s @ %s = %s" % (fmt_num(line.qty), line.description, fmt_price(line.unit_price),
                                           fmt(line.total)))
    out.append("Subtotal: %s" % fmt(inv.subtotal))
    if inv.discount_percent:
        out.append("Discount %s%%: -%s" % (fmt_num(inv.discount_percent), fmt(inv.discount)))
    out.append("Tax %s%%: %s" % (fmt_num(inv.tax_percent), fmt(inv.tax)))
    out.append("Total: %s" % fmt(inv.total))
    return "\n".join(out)
