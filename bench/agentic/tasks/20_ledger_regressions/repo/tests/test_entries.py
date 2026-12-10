import os
import tempfile
import unittest

from ledger import Entry, load, parse_line


class TestEntries(unittest.TestCase):
    def test_parse_line(self):
        self.assertEqual(parse_line("2024-01-05 | food | -12.50 | lunch\n"), Entry("2024-01-05", "food", -1250, "lunch"))
        self.assertEqual(parse_line("2024-01-01|salary|3,000.00"), Entry("2024-01-01", "salary", 300000, ""))
        self.assertEqual(parse_line("2024-01-03 | rent | -950.00 | flat | incl. heating").memo, "flat | incl. heating")

    def test_parse_errors(self):
        for bad in ["2024-01-05 | food", "05.01.2024 | food | 1.00", "2024-01-05 |  | 1.00", "2024-01-05 | x | 1,2.345"]:
            with self.assertRaises(ValueError):
                parse_line(bad)

    def test_load_sample(self):
        entries = load("data/sample.ledger")
        self.assertEqual(len(entries), 14)
        self.assertEqual(entries[1], Entry("2024-01-03", "rent", -95000, "flat | incl. heating"))

    def test_load_error_line(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "bad.ledger")
            with open(p, "w") as f:
                f.write("# x\n2024-01-01 | a | 1.00\n2024-01-02 | b | oops\n")
            with self.assertRaises(ValueError) as cm:
                load(p)
            self.assertIn("bad.ledger:3:", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
