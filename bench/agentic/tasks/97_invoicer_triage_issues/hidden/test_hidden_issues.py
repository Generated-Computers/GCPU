"""hidden tests for issues #12, #15, #18 (variants beyond the repros in ISSUES.md)"""
import csv
import io
import os
import re
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal

from invoicer import InvoiceError, compute_totals, parse_text, render

D = Decimal


def totals(text):
    return compute_totals(parse_text(text))


def out(text, fmt):
    inv = parse_text(text)
    return render(inv, compute_totals(inv), fmt)


class Issue12(unittest.TestCase):
    def test_quantities(self):
        inv = parse_text("1,000 x M4 screws @ 0.02\n12,345,678 x Grain @ 0.001\n"
                         "1,234.5 x Cable (m) @ 0.80\n2,500 x Labels @ 0.04 -5%\n7 x Plain @ 1.00\n")
        self.assertEqual([i.qty for i in inv.items], [D(1000), D(12345678), D("1234.5"), D(2500), D(7)])
        t = compute_totals(inv)
        self.assertEqual([l.amount for l in t.lines],
                         [D("20.00"), D("12345.68"), D("987.60"), D("95.00"), D("7.00")])

    def test_prices(self):
        inv = parse_text("1 x Laptop @ 1,299.00\n2 x Server @ 12,000\n3 x Rack, 42U @ 1,050.50 -10%\n")
        self.assertEqual([i.unit_price for i in inv.items], [D("1299.00"), D(12000), D("1050.50")])
        self.assertEqual([i.description for i in inv.items], ["Laptop", "Server", "Rack, 42U"])
        self.assertEqual(compute_totals(inv).subtotal, D("28135.35"))

    def test_invalid_grouping_rejected(self):
        for line in ("1,5 x Thing @ 1.00", "12,50 x Thing @ 1.00", "1,0000 x Thing @ 1.00",
                     ",100 x Thing @ 1.00", "1,000, x Thing @ 1.00", "1 x Thing @ 2,50",
                     "1 x Thing @ 1,00.00", "abc x Thing @ 1.00"):
            with self.assertRaises(InvoiceError, msg=line):
                parse_text("invoice: Z\n" + line + "\n")

    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "screws.inv")
            with open(p, "w") as fh:
                fh.write("invoice: W-1\ntax: 10%\n1,000 x M4 screws @ 0.02\n1 x Laptop @ 1,299.00\n")
            r = subprocess.run([sys.executable, "-m", "invoicer", p, "-f", "csv"],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("Total,,,,1450.90", r.stdout)


class Issue15(unittest.TestCase):
    def test_issue_repro(self):
        t = totals("tax: 8.25%\n3 x Sticker pack @ 1.15\n1 x Pen @ 0.85\n2 x Notebook @ 3.10\n")
        self.assertEqual((t.subtotal, t.tax, t.total), (D("10.50"), D("0.87"), D("11.37")))

    def test_exempt_and_discount(self):
        t = totals("tax: 7%\n1 x A @ 0.50\n1 x B @ 0.50\n1 x C @ 0.50\n4 x D @ 2.50 -15%\n"
                   "1 x Freight @ 10.00 [exempt]\n")
        self.assertEqual(t.subtotal, D("20.00"))
        self.assertEqual(t.tax, D("0.70"))      # 7 % of 10.00 (per line it would be 0.72)
        self.assertEqual(t.total, D("20.70"))

    def test_rounds_down_once(self):
        t = totals("tax: 19%\n1 x A @ 0.13\n1 x B @ 0.13\n1 x C @ 0.13\n1 x D @ 0.13\n")
        self.assertEqual(t.tax, D("0.10"))      # 0.0988 -> 0.10 (per line 4 x 0.02 = 0.08)

    def test_half_up_once(self):
        t = totals("tax: 10%\n1 x A @ 0.03\n1 x B @ 0.02\n")
        self.assertEqual(t.tax, D("0.01"))      # 0.005 -> 0.01

    def test_rendered(self):
        md = out("tax: 8.25%\n3 x Sticker pack @ 1.15\n1 x Pen @ 0.85\n2 x Notebook @ 3.10\n", "md")
        self.assertIn("- Tax 8.25%: 0.87 EUR", md.splitlines())
        self.assertIn("- Total: 11.37 EUR", md.splitlines())


def md_rows(md):
    return [l for l in md.splitlines() if l.startswith("|")]


def split_row(row):
    parts = re.split(r"(?<!\\)\|", row)
    assert parts[0] == "" and parts[-1].strip() == "", row
    return [p.strip() for p in parts[1:-1]]


def unescape(cell):
    return cell.replace("\\|", "|").replace("&#124;", "|").replace("&vert;", "|").replace("&#x7C;", "|")


class Issue18(unittest.TestCase):
    TEXT = ("invoice: P-9\ncustomer: Pipe | Co\ndate: 2024-06-01\ntax: 10%\n"
            "2 x HDMI cable | 2 m @ 7.50\n1 x a|b|c @ 1.00 [exempt]\n1 x Plain @ 3.00 -50%\n")

    def test_markdown_cells(self):
        rows = md_rows(out(self.TEXT, "md"))
        self.assertEqual(len(rows), 5)
        cells = [split_row(r) for r in rows]
        for c in cells:
            self.assertEqual(len(c), 5, c)
        self.assertEqual([unescape(c[0]) for c in cells[2:]],
                         ["HDMI cable | 2 m", "a|b|c (tax exempt)", "Plain"])
        self.assertEqual(cells[2][1:], ["2", "7.50", "", "15.00"])
        self.assertEqual(cells[4][1:], ["1", "3.00", "50%", "1.50"])
        self.assertEqual(rows[0], "| Description | Qty | Unit price | Discount | Amount |")

    def test_markdown_unchanged_without_pipes(self):
        md = out("invoice: T-7\ncustomer: Acme\ndate: 2024-05-01\ntax: 10%\n"
                 "2 x Gadget @ 5.00 -10%\n1 x Shipping @ 4.00 [exempt]\n", "md")
        self.assertEqual(md, "# Invoice T-7\n\n**Customer:** Acme\n\n**Date:** 2024-05-01\n\n"
                             "| Description | Qty | Unit price | Discount | Amount |\n"
                             "| --- | ---: | ---: | ---: | ---: |\n"
                             "| Gadget | 2 | 5.00 | 10% | 9.00 |\n"
                             "| Shipping (tax exempt) | 1 | 4.00 |  | 4.00 |\n\n"
                             "- Subtotal: 13.00 EUR\n- Tax 10%: 0.90 EUR\n- Total: 13.90 EUR\n")

    def test_text_and_csv_verbatim(self):
        text = out(self.TEXT, "text")
        self.assertIn("HDMI cable | 2 m", text)
        self.assertIn("a|b|c (tax exempt)", text)
        self.assertNotIn("\\|", text)
        self.assertNotIn("&#124;", text)
        rows = list(csv.reader(io.StringIO(out(self.TEXT, "csv"))))
        self.assertEqual([r[0] for r in rows[1:4]], ["HDMI cable | 2 m", "a|b|c (tax exempt)", "Plain"])


if __name__ == "__main__":
    unittest.main()
