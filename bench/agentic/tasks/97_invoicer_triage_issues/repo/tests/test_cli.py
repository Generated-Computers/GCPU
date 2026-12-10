import contextlib
import io
import os
import tempfile
import unittest

from invoicer.cli import main

SAMPLE = os.path.join(os.path.dirname(__file__), "..", "examples", "sample.inv")


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = main(list(argv))
    return rc, out.getvalue(), err.getvalue()


class CliTest(unittest.TestCase):
    def test_sample_markdown(self):
        rc, out, err = run(SAMPLE, "--format", "md")
        self.assertEqual(rc, 0, err)
        self.assertIn("| Widget, blue | 3 | 19.99 |  | 59.97 |", out)
        self.assertIn("- Total: 232.77 EUR", out)

    def test_output_file(self):
        with tempfile.TemporaryDirectory() as d:
            dest = os.path.join(d, "out.csv")
            rc, out, err = run(SAMPLE, "-f", "csv", "-o", dest)
            self.assertEqual((rc, out), (0, ""))
            self.assertIn("Total,,,,232.77", open(dest, encoding="utf-8").read())

    def test_parse_error(self):
        with tempfile.TemporaryDirectory() as d:
            bad = os.path.join(d, "bad.inv")
            with open(bad, "w") as fh:
                fh.write("invoice: X\n1 x Thing @ 1.00\nthree x Thing @ 1.00\n")
            rc, out, err = run(bad)
            self.assertEqual(rc, 1)
            self.assertIn("line 3: bad quantity 'three'", err)


if __name__ == "__main__":
    unittest.main()
