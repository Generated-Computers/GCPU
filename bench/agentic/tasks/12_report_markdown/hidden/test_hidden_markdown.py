import contextlib
import io
import unittest
from decimal import Decimal

import salesrep
from salesrep.cli import main

SUMMARY = [("South", 9, Decimal("215.50")), ("North", 14, Decimal("183.97"))]


def run(argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = main(argv)
    return code, out.getvalue()


class HiddenMarkdown(unittest.TestCase):
    def test_function(self):
        self.assertEqual(salesrep.format_markdown(SUMMARY, "region"),
                         "| region | units | revenue |\n"
                         "| --- | ---: | ---: |\n"
                         "| South | 9 | 215.50 |\n"
                         "| North | 14 | 183.97 |\n"
                         "| **Total** | 23 | 399.47 |\n")

    def test_registered_and_exported(self):
        from salesrep.formatters import FORMATTERS, format_markdown
        self.assertIs(FORMATTERS["markdown"], format_markdown)
        self.assertIs(salesrep.format_markdown, format_markdown)
        self.assertIs(FORMATTERS["csv"], salesrep.format_csv)

    def test_empty(self):
        self.assertEqual(salesrep.format_markdown([], "product"),
                         "| product | units | revenue |\n| --- | ---: | ---: |\n| **Total** | 0 | 0.00 |\n")

    def test_pipe_escaped_and_decimals(self):
        out = salesrep.format_markdown([("A|B", 1, Decimal("7")), ("C", 2, Decimal("1.5"))], "product")
        self.assertEqual(out.splitlines()[2:], ["| A\\|B | 1 | 7.00 |", "| C | 2 | 1.50 |",
                                                "| **Total** | 3 | 8.50 |"])

    def test_cli_product(self):
        code, out = run(["data/sample.csv", "--format", "markdown", "--by", "product"])
        self.assertEqual(code, 0)
        self.assertEqual(out,
                         "| product | units | revenue |\n"
                         "| --- | ---: | ---: |\n"
                         "| Gizmo | 4 | 396.00 |\n"
                         "| Gadget | 8 | 159.92 |\n"
                         "| Widget | 18 | 45.00 |\n"
                         "| **Total** | 30 | 600.92 |\n")

    def test_cli_region_top(self):
        code, out = run(["data/sample.csv", "--by", "region", "--top", "2", "--format", "markdown"])
        self.assertEqual(code, 0)
        self.assertEqual(out, salesrep.format_markdown(SUMMARY, "region"))

    def test_other_formats_unchanged(self):
        code, out = run(["data/sample.csv", "--format", "csv", "--top", "1"])
        self.assertEqual(out, "region,units,revenue\nSouth,9,215.50\nTOTAL,9,215.50\n")


if __name__ == "__main__":
    unittest.main()
