"""CSV reports."""
import csv
import io

from .models import grand_total, line_total


def _fmt_money(cents):
    return "$%d.%02d" % (cents // 100, cents % 100)


def _slug(text):
    return text.strip().lower().replace(" ", "-")


def export_csv(items, title="report"):
    buf = io.StringIO()
    buf.write("# %s\n" % _slug(title))
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["name", "unit", "qty", "total"])
    for it in items:
        w.writerow([it.name, _fmt_money(it.cents), it.qty, _fmt_money(line_total(it))])
    w.writerow(["TOTAL", "", "", _fmt_money(grand_total(items))])
    return buf.getvalue()
