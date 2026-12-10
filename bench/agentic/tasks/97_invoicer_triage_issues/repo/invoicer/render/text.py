"""Plain text: aligned columns, numbers right-aligned."""
from .common import COLUMNS, line_cells, summary


def render(invoice, totals):
    rows = [list(COLUMNS)] + [line_cells(line) for line in totals.lines]
    widths = [max(len(row[i]) for row in rows) for i in range(len(COLUMNS))]
    out = ["Invoice %s" % invoice.number, "Customer: %s" % invoice.customer,
           "Date: %s" % invoice.date, ""]
    for row in rows:
        cells = [row[0].ljust(widths[0])] + [c.rjust(w) for c, w in zip(row[1:], widths[1:])]
        out.append("  ".join(cells).rstrip())
    out.append("")
    sums = summary(invoice, totals)
    lw = max(len(label) for label, _ in sums)
    aw = max(len(amount) for _, amount in sums)
    for label, amount in sums:
        out.append("%s  %s %s" % (label.ljust(lw), amount.rjust(aw), invoice.currency))
    return "\n".join(out) + "\n"
