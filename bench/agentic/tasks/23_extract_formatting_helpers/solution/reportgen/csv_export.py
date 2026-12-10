"""CSV reports."""
import csv
import io

from .formatting import format_money, slugify
from .models import grand_total, line_total


def export_csv(items, title="report"):
    buf = io.StringIO()
    buf.write("# %s\n" % slugify(title))
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["name", "unit", "qty", "total"])
    for it in items:
        w.writerow([it.name, format_money(it.cents), it.qty, format_money(line_total(it))])
    w.writerow(["TOTAL", "", "", format_money(grand_total(items))])
    return buf.getvalue()
