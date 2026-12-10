"""HTML reports."""
import html
import re

from .models import grand_total, line_total

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def _format_money(cents):
    """Integer cents -> '$1,234.56'; negative amounts as '-$1.50'."""
    sign = "-" if cents < 0 else ""
    cents = abs(cents)
    return "%s$%s.%02d" % (sign, "{:,}".format(cents // 100), cents % 100)


def _make_slug(title):
    """'Q3 Sales -- Final!' -> 'q3-sales-final'; titles without letters/digits -> 'untitled'."""
    return _NON_ALNUM.sub("-", title.lower()).strip("-") or "untitled"


def export_html(items, title="report"):
    rows = []
    for it in items:
        rows.append("<tr><td>%s</td><td>%s</td><td>%d</td><td>%s</td></tr>"
                    % (html.escape(it.name), _format_money(it.cents), it.qty, _format_money(line_total(it))))
    rows.append("<tr class=\"total\"><td colspan=\"3\">Total</td><td>%s</td></tr>"
                % _format_money(grand_total(items)))
    return ("<h1>%s</h1>\n<table id=\"%s\">\n%s\n</table>\n"
            % (html.escape(title), _make_slug(title), "\n".join(rows)))
