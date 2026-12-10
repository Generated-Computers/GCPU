import io
import os
import tempfile
import unittest

from textkit.cli import main
from textkit.report import transfer_report


class Cli(unittest.TestCase):
    def run_cli(self, *argv):
        out = io.StringIO()
        rc = main(list(argv), out=out)
        return rc, out.getvalue()

    def test_bytes(self):
        self.assertEqual(self.run_cli("bytes", "1536", "999"), (0, "1.5 KB\n999 B\n"))

    def test_duration(self):
        self.assertEqual(self.run_cli("duration", "90m", "3725"), (0, "1h 30m 00s\n1h 02m 05s\n"))

    def test_table(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.csv")
            with open(path, "w") as f:
                f.write("name,qty\nbolt,1500\nnut,7\n")
            rc, out = self.run_cli("table", path)
        self.assertEqual(rc, 0)
        self.assertEqual(out, "name |   qty\n-----+------\nbolt | 1,500\nnut  |     7\n")


class Report(unittest.TestCase):
    def test_report(self):
        text = transfer_report([("a.bin", 500, 1000, 30), ("b.bin", 2000, 2000, 95)])
        self.assertEqual(text.split("\n"), [
            "Transfers",
            "=========",
            "",
            "name  |   done | size |      % |   time",
            "------+--------+------+--------+-------",
            "a.bin |  500 B | 1 KB |  50.0% |    30s",
            "b.bin |   2 KB | 2 KB | 100.0% | 1m 35s",
            "total | 2.5 KB | 3 KB |  83.3% | 2m 05s",
        ])


if __name__ == "__main__":
    unittest.main()
