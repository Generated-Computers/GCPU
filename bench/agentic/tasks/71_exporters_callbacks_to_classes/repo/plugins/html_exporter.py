"""Example plugin: an HTML table with zebra-striped rows.

    python -m tabular examples/people.csv --plugin plugins/html_exporter.py -f html
"""
import html

from tabular.exporters import register_exporter


def begin(out, columns, state):
    out.write("<table>\n  <thead>\n    <tr>")
    out.write("".join("<th>%s</th>" % html.escape(c) for c in columns))
    out.write("</tr>\n  </thead>\n  <tbody>\n")
    state["rows"] = 0


def row(out, columns, values, state):
    state["rows"] += 1
    css = "odd" if state["rows"] % 2 else "even"
    cells = "".join("<td>%s</td>" % html.escape(v) for v in values)
    out.write('    <tr class="%s">%s</tr>\n' % (css, cells))


def end(out, columns, state):
    out.write("  </tbody>\n</table>\n<!-- %d rows -->\n" % state["rows"])


register_exporter("html", begin, row, end)
