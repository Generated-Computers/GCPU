import os
import tempfile
import unittest

import envfile
from envfile import EnvSyntaxError, parse


class TestParse(unittest.TestCase):
    def test_basic(self):
        text = "# settings\n\nNAME=demo\nexport PORT=8080\nEMPTY=\n"
        self.assertEqual(parse(text), {"NAME": "demo", "PORT": "8080", "EMPTY": ""})

    def test_inline_comment_unquoted(self):
        self.assertEqual(parse("PORT=5432   # db port"), {"PORT": "5432"})
        self.assertEqual(parse("URL=/page#top"), {"URL": "/page#top"})

    def test_quotes(self):
        text = "A='literal ${X} \\n'\nB=\"tab\\there\"\nC=\"say \\\"hi\\\"\"\n"
        self.assertEqual(parse(text), {"A": "literal ${X} \\n", "B": "tab\there", "C": 'say "hi"'})

    def test_interpolation(self):
        text = "BASE=/srv\nDATA=${BASE}/data\nHOME_DIR=\"${HOME}/x\"\nMISSING=${NOPE}\n"
        got = parse(text, {"HOME": "/home/u"})
        self.assertEqual(got["DATA"], "/srv/data")
        self.assertEqual(got["HOME_DIR"], "/home/u/x")
        self.assertEqual(got["MISSING"], "")

    def test_errors(self):
        with self.assertRaises(EnvSyntaxError) as cm:
            parse("OK=1\nnot a pair\n")
        self.assertEqual(cm.exception.lineno, 2)
        with self.assertRaises(EnvSyntaxError):
            parse("1BAD=x")
        with self.assertRaises(EnvSyntaxError):
            parse("Q=\"open")

    def test_load_into_environ(self):
        fd, path = tempfile.mkstemp(suffix=".env")
        os.close(fd)
        try:
            with open(path, "w") as fh:
                fh.write("A=1\nB=2\n")
            environ = {"A": "keep"}
            envfile.load_into_environ(path, environ)
            self.assertEqual(environ, {"A": "keep", "B": "2"})
        finally:
            os.remove(path)


if __name__ == "__main__":
    unittest.main()
