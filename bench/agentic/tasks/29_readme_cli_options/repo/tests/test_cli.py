import io
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

from logslice import cli

LOG = """2026-03-01T10:00:00Z INFO service started
2026-03-01T10:05:00Z DEBUG cache warm
2026-03-01T10:10:00Z WARNING connection timeout to db
2026-03-01T10:15:00Z ERROR connection refused
not a log line
2026-03-01T10:20:00Z INFO recovered
"""


class TestCli(unittest.TestCase):
    def run_cli(self, *args):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "app.log")
            with open(path, "w") as f:
                f.write(LOG)
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                cli.main(list(args) + [path])
            return out.getvalue(), err.getvalue()

    def test_default_level(self):
        out, err = self.run_cli()
        self.assertEqual(len(out.splitlines()), 4)
        self.assertEqual(err, "4 of 5 lines\n")

    def test_grep_and_time(self):
        out, _ = self.run_cli("-g", "timeout", "--grep", "refused", "--since", "2026-03-01T10:12:00Z", "-q")
        self.assertEqual(out, "2026-03-01T10:15:00Z ERROR connection refused\n")

    def test_invert_context_limit(self):
        out, _ = self.run_cli("-g", "connection", "-v", "-l", "debug", "-n", "2", "-q")
        self.assertEqual(out.splitlines(), ["2026-03-01T10:00:00Z INFO service started",
                                            "2026-03-01T10:05:00Z DEBUG cache warm"])
        out, _ = self.run_cli("-g", "refused", "-C", "1", "-q")
        self.assertEqual(len(out.splitlines()), 3)

    def test_json(self):
        out, _ = self.run_cli("--format", "json", "-l", "error", "--tz", "CET", "-q")
        self.assertEqual(out, '{"time": "2026-03-01T10:15:00+00:00", "level": "error", "message": "connection refused"}\n')


if __name__ == "__main__":
    unittest.main()
