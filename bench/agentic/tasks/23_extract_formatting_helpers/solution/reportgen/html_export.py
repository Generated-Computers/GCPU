"""HTML reports."""
import html

from . import formatting
from .models import grand_total, line_total


def export_html(items, title="report"):
    money = formatting.format_money
    rows = []
    for it in items:
        rows.append("<tr><td>%s</td><td>%s</td><td>%d</td><td>%s</td></tr>"
                    % (html.escape(it.name), money(it.cents), it.qty, money(line_total(it))))
    rows.append("<tr class=\"total\"><td colspan=\"3\">Total</td><td>%s</td></tr>"
                % money(grand_total(items)))
    return ("<h1>%s</h1>\n<table id=\"%s\">\n%s\n</table>\n"
            % (html.escape(title), formatting.slugify(title), "\n".join(rows)))
