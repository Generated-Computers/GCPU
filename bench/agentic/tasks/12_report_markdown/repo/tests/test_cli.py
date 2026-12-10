import contextlib
import io
import unittest

from salesrep.cli import main


def run(argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = main(argv)
    return code, out.getvalue()


class TestCli(unittest.TestCase):
    def test_csv_top(self):
        code, out = run(["data/sample.csv", "--format", "csv", "--top", "2"])
        self.assertEqual(code, 0)
        self.assertEqual(out, "region,units,revenue\nSouth,9,215.50\nNorth,14,183.97\nTOTAL,23,399.47\n")

    def test_default_text(self):
        code, out = run(["data/sample.csv", "--by", "product"])
        self.assertEqual(code, 0)
        self.assertEqual(out.splitlines()[0].split(), ["product", "units", "revenue"])
        self.assertEqual(out.splitlines()[-1].split(), ["TOTAL", "30", "600.92"])

    def test_missing_file(self):
        with contextlib.redirect_stderr(io.StringIO()):
            code, _ = run(["data/nope.csv"])
        self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main()
