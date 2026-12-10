"""Pieces shared by all renderers."""
from ..discounts import discount_label
from ..money import fmt_money, fmt_qty

COLUMNS = ("Description", "Qty", "Unit price", "Discount", "Amount")


def line_cells(line):
    """The table cells of one totals.Line, as plain strings (the description verbatim)."""
    item = line.item
    desc = item.description + (" (tax exempt)" if item.exempt else "")
    return [desc, fmt_qty(item.qty), fmt_money(item.unit_price), discount_label(item),
            fmt_money(line.amount)]


def summary(invoice, totals):
    """(label, amount) pairs printed under the table."""
    return [("Subtotal", fmt_money(totals.subtotal)),
            ("Tax %s%%" % fmt_qty(invoice.tax_rate * 100), fmt_money(totals.tax)),
            ("Total", fmt_money(totals.total))]
