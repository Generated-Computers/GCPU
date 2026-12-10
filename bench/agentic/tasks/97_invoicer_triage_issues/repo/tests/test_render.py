import csv
import io
import unittest

from invoicer import compute_totals, parse_text, render

TEXT = ("invoice: T-7\ncustomer: Acme\ndate: 2024-05-01\ntax: 10%\n"
        "2 x Gadget @ 5.00 -10%\n1 x Shipping @ 4.00 [exempt]\n")


def out(fmt, text=TEXT):
    inv = parse_text(text)
    return render(inv, compute_totals(inv), fmt)


class RenderTest(unittest.TestCase):
    def test_text(self):
        self.assertEqual(out("text"), (
            "Invoice T-7\nCustomer: Acme\nDate: 2024-05-01\n\n"
            "Description            Qty  Unit price  Discount  Amount\n"
            "Gadget                   2        5.00       10%    9.00\n"
            "Shipping (tax exempt)    1        4.00              4.00\n"
            "\nSubtotal  13.00 EUR\nTax 10%    0.90 EUR\nTotal     13.90 EUR\n"))

    def test_markdown(self):
        lines = out("md").splitlines()
        self.assertEqual(lines[0], "# Invoice T-7")
        self.assertIn("| Description | Qty | Unit price | Discount | Amount |", lines)
        self.assertIn("| Gadget | 2 | 5.00 | 10% | 9.00 |", lines)
        self.assertIn("| Shipping (tax exempt) | 1 | 4.00 |  | 4.00 |", lines)
        self.assertEqual(lines[-1], "- Total: 13.90 EUR")

    def test_csv(self):
        rows = list(csv.reader(io.StringIO(out("csv", "1 x Widget, blue @ 2.00\n"))))
        self.assertEqual(rows[0], ["Description", "Qty", "Unit price", "Discount", "Amount"])
        self.assertEqual(rows[1], ["Widget, blue", "1", "2.00", "", "2.00"])
        self.assertEqual(rows[-1], ["Total", "", "", "", "2.00"])

    def test_unknown_format(self):
        with self.assertRaises(ValueError):
            out("pdf")


if __name__ == "__main__":
    unittest.main()
