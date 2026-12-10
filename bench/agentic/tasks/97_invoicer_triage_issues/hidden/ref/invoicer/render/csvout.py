"""CSV: one row per line item, then the totals (label in the first column, amount in the last)."""
import csv
import io

from .common import COLUMNS, line_cells, summary


def render(invoice, totals):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(COLUMNS)
    for line in totals.lines:
        w.writerow(line_cells(line))
    for label, amount in summary(invoice, totals):
        w.writerow([label, "", "", "", amount])
    return buf.getvalue()
