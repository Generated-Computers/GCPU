"""Example plugin: an HTML table with zebra-striped rows.

    python -m tabular examples/people.csv --plugin plugins/html_exporter.py -f html
"""
import html

from tabular.exporters import Exporter


class HtmlExporter(Exporter):
    name = "html"

    def begin(self):
        self.out.write("<table>\n  <thead>\n    <tr>")
        self.out.write("".join("<th>%s</th>" % html.escape(c) for c in self.columns))
        self.out.write("</tr>\n  </thead>\n  <tbody>\n")
        self.rows = 0

    def write_row(self, values):
        self.rows += 1
        css = "odd" if self.rows % 2 else "even"
        cells = "".join("<td>%s</td>" % html.escape(v) for v in values)
        self.out.write('    <tr class="%s">%s</tr>\n' % (css, cells))

    def end(self):
        self.out.write("  </tbody>\n</table>\n<!-- %d rows -->\n" % self.rows)
