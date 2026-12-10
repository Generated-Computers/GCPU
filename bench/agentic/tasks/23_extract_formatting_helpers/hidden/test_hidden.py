import ast
import json
import os
import unittest

from reportgen import LineItem, csv_export, formatting, html_export, json_export

OLD_HELPERS = {"_fmt_money", "_slug", "_money", "_slugify", "_format_money", "_make_slug"}
ITEMS = [LineItem("Refund", -150, 1), LineItem("Server", 123456, 2)]
TITLE = "Q3 Sales -- Final!"


class Hidden(unittest.TestCase):
    def test_format_money(self):
        cases = {0: "$0.00", 5: "$0.05", 250: "$2.50", 123456: "$1,234.56", 123456789: "$1,234,567.89",
                 -150: "-$1.50", -99: "-$0.99", -100000: "-$1,000.00"}
        for cents, want in cases.items():
            self.assertEqual(formatting.format_money(cents), want, cents)

    def test_slugify(self):
        cases = {TITLE: "q3-sales-final", "  Weekly   Report ": "weekly-report", "!!!": "untitled", "": "untitled",
                 "Report 2026/Q1": "report-2026-q1"}
        for text, want in cases.items():
            self.assertEqual(formatting.slugify(text), want, text)

    def test_csv_fixed(self):
        self.assertEqual(csv_export.export_csv(ITEMS, title=TITLE),
                         "# q3-sales-final\n"
                         "name,unit,qty,total\n"
                         "Refund,-$1.50,1,-$1.50\n"
                         'Server,"$1,234.56",2,"$2,469.12"\n'
                         'TOTAL,,,"$2,467.62"\n')

    def test_json_fixed(self):
        doc = json.loads(json_export.export_json(ITEMS, title="!!!"))
        self.assertEqual(doc["id"], "untitled")
        self.assertEqual(doc["items"][0], {"name": "Refund", "unit": "-$1.50", "qty": 1, "total": "-$1.50"})
        self.assertEqual(doc["total"], "$2,467.62")

    def test_html_unchanged(self):
        out = html_export.export_html(ITEMS, title=TITLE)
        self.assertEqual(out, "<h1>Q3 Sales -- Final!</h1>\n<table id=\"q3-sales-final\">\n"
                              "<tr><td>Refund</td><td>-$1.50</td><td>1</td><td>-$1.50</td></tr>\n"
                              "<tr><td>Server</td><td>$1,234.56</td><td>2</td><td>$2,469.12</td></tr>\n"
                              "<tr class=\"total\"><td colspan=\"3\">Total</td><td>$2,467.62</td></tr>\n</table>\n")

    def test_exporters_use_shared_helpers(self):
        orig_m, orig_s = formatting.format_money, formatting.slugify

        def fake_m(cents):
            return "MONEY_%d" % cents

        def fake_s(text):
            return "SLUG_" + text

        saved = [(formatting, "format_money", orig_m), (formatting, "slugify", orig_s)]
        formatting.format_money, formatting.slugify = fake_m, fake_s
        try:
            for mod in (csv_export, json_export, html_export):
                for k, v in list(vars(mod).items()):
                    if v is orig_m or v is orig_s:
                        saved.append((mod, k, v))
                        setattr(mod, k, fake_m if v is orig_m else fake_s)
            items = [LineItem("A", 7, 3)]
            c = csv_export.export_csv(items, title="Tx")
            for marker in ("MONEY_7", "MONEY_21", "SLUG_Tx"):
                self.assertIn(marker, c, "csv_export does not use reportgen.formatting")
            j = json.loads(json_export.export_json(items, title="Tx"))
            self.assertEqual((j["id"], j["total"], j["items"][0]["unit"]), ("SLUG_Tx", "MONEY_21", "MONEY_7"),
                             "json_export does not use reportgen.formatting")
            h = html_export.export_html(items, title="Tx")
            for marker in ("MONEY_7", "MONEY_21", "SLUG_Tx"):
                self.assertIn(marker, h, "html_export does not use reportgen.formatting")
        finally:
            for mod, k, v in saved:
                setattr(mod, k, v)

    def test_private_copies_removed(self):
        pkg = os.path.dirname(formatting.__file__)
        for name in ("csv_export.py", "json_export.py", "html_export.py"):
            with open(os.path.join(pkg, name)) as f:
                tree = ast.parse(f.read())
            defs = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
            self.assertFalse(defs & OLD_HELPERS, "%s still defines %s" % (name, sorted(defs & OLD_HELPERS)))


if __name__ == "__main__":
    unittest.main()
