import json
import unittest

from reportgen import LineItem, export_csv, export_html, export_json

ITEMS = [LineItem("Widget", 250, 4), LineItem("Gadget", 199, 1)]


class TestExports(unittest.TestCase):
    def test_csv(self):
        self.assertEqual(export_csv(ITEMS, title="Weekly Report"),
                         "# weekly-report\n"
                         "name,unit,qty,total\n"
                         "Widget,$2.50,4,$10.00\n"
                         "Gadget,$1.99,1,$1.99\n"
                         "TOTAL,,,$11.99\n")

    def test_json(self):
        doc = json.loads(export_json(ITEMS, title="Weekly Report"))
        self.assertEqual(doc["id"], "weekly-report")
        self.assertEqual(doc["items"][0], {"name": "Widget", "unit": "$2.50", "qty": 4, "total": "$10.00"})
        self.assertEqual(doc["total"], "$11.99")

    def test_html(self):
        out = export_html(ITEMS, title="Weekly Report")
        self.assertIn('<table id="weekly-report">', out)
        self.assertIn("<tr><td>Widget</td><td>$2.50</td><td>4</td><td>$10.00</td></tr>", out)
        self.assertIn('<td colspan="3">Total</td><td>$11.99</td>', out)


if __name__ == "__main__":
    unittest.main()
