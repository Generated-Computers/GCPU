import contextlib
import io
import os
import tempfile
import unittest

from confini import ConfigError, load
from confini.cli import main


class TestLoader(unittest.TestCase):
    def test_example(self):
        cfg = load("examples/app.ini")
        self.assertEqual(cfg["server"], {"host": "example.org", "port": 8080, "debug": False})
        self.assertEqual(cfg["db"]["timeout"], 2.5)

    def test_error_source(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "bad.ini")
            with open(p, "w") as f:
                f.write("[s]\nok = 1\n???\n")
            with self.assertRaises(ConfigError) as cm:
                load(p)
            self.assertEqual(str(cm.exception), p + ":3: expected 'key = value'")

    def test_cli_get(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main(["examples/app.ini", "--get", "db.url"]), 0)
        self.assertEqual(out.getvalue(), '"postgres://db.internal/app"\n')


if __name__ == "__main__":
    unittest.main()
