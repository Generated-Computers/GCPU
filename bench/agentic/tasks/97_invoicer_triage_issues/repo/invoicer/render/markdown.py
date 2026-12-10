"""Markdown: a GitHub-flavoured table of the lines, then the totals as a list."""
from .common import COLUMNS, line_cells, summary

ALIGN = ("---", "---:", "---:", "---:", "---:")


def _row(cells):
    return "| " + " | ".join(cells) + " |"


def render(invoice, totals):
    out = ["# Invoice %s" % invoice.number, "",
           "**Customer:** %s" % invoice.customer, "",
           "**Date:** %s" % invoice.date, "",
           _row(COLUMNS), _row(ALIGN)]
    out += [_row(line_cells(line)) for line in totals.lines]
    out.append("")
    for label, amount in summary(invoice, totals):
        out.append("- %s: %s %s" % (label, amount, invoice.currency))
    return "\n".join(out) + "\n"
