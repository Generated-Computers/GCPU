"""Output formats. Each formatter takes (summary, by) and returns the whole report as a string ending in a newline.

`summary` is the list returned by summarize(): [(key, units, revenue)], revenue a Decimal.
"""
import csv
import io

from .summary import totals


def _money(value):
    return "{:.2f}".format(value)


def format_text(summary, by):
    units, revenue = totals(summary)
    rows = [(by, "units", "revenue")]
    rows += [(k, str(u), _money(r)) for k, u, r in summary]
    rows.append(("TOTAL", str(units), _money(revenue)))
    w0 = max(len(r[0]) for r in rows)
    w1 = max(len(r[1]) for r in rows)
    w2 = max(len(r[2]) for r in rows)
    lines = ["%-*s  %*s  %*s" % (w0, a, w1, b, w2, c) for a, b, c in rows]
    return "\n".join(lines) + "\n"


def format_csv(summary, by):
    units, revenue = totals(summary)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow([by, "units", "revenue"])
    for k, u, r in summary:
        w.writerow([k, u, _money(r)])
    w.writerow(["TOTAL", units, _money(revenue)])
    return buf.getvalue()


def format_markdown(summary, by):
    units, revenue = totals(summary)

    def row(cells):
        return "| " + " | ".join(str(c).replace("|", "\\|") for c in cells) + " |"
    lines = [row([by, "units", "revenue"]), "| --- | ---: | ---: |"]
    lines += [row([k, u, _money(r)]) for k, u, r in summary]
    lines.append(row(["**Total**", units, _money(revenue)]))
    return "\n".join(lines) + "\n"


FORMATTERS = {
    "text": format_text,
    "csv": format_csv,
    "markdown": format_markdown,
}
