import io
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout

import confl
from confl import ConfError, Lexer, dumps, loads
from confl.__main__ import main

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

APP = {
    "name": "web-frontend",
    "homepage": "https://example.com/docs#install",
    "port": 8080,
    "debug": False,
    "ratio": 0.75,
    "data_dir": "C:\\srv\\data\\",
    "greeting": 'say "hi"',
    "pattern": "^[a-z]+#\\d+$",
    "tags": ["blue", "green#2"],
    "motd": 'Welcome to web-frontend!\n# this line is part of the text\nHave a "nice" day.\n',
    "database": {"host": "db.local", "port": 5432},
}


def err_pos(text):
    try:
        loads(text)
    except ConfError as e:
        return (e.line, e.col)
    raise AssertionError("no ConfError for %r" % text)


class HiddenExamples(unittest.TestCase):
    def test_app_conf(self):
        self.assertEqual(confl.load(os.path.join(ROOT, "examples", "app.conf")), APP)

    def test_cli_app(self):
        out = io.StringIO()
        with redirect_stdout(out):
            rc = main([os.path.join(ROOT, "examples", "app.conf")])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out.getvalue()), APP)

    def test_cli_broken(self):
        err = io.StringIO()
        path = os.path.join(ROOT, "examples", "broken.conf")
        with redirect_stderr(err):
            rc = main([path])
        self.assertEqual(rc, 1)
        self.assertEqual(err.getvalue().strip(), "%s: line 12, col 9: expected '=' after key 'retries', got 3" % path)


class HiddenComments(unittest.TestCase):
    def test_hash_in_strings(self):
        self.assertEqual(loads('a = "x#y"  # c\nb = \'#\'\nc = """\n#1\n # 2\n"""\n'),
                         {"a": "x#y", "b": "#", "c": "#1\n # 2\n"})

    def test_comments_everywhere(self):
        text = "# top\n\n  # indented\na = 1# tight\nl = [ # open\n  1, # one\n  # alone\n  2\n] # close\n[s] # sec\nk = 'v' #\n"
        self.assertEqual(loads(text), {"a": 1, "l": [1, 2], "s": {"k": "v"}})

    def test_comment_quote_after_string(self):
        self.assertEqual(loads('a = "x"  # say "hi"\n'), {"a": "x"})


class HiddenEscapes(unittest.TestCase):
    def test_trailing_backslash(self):
        self.assertEqual(loads(r'p = "C:\\"' + "\n"), {"p": "C:\\"})
        self.assertEqual(loads(r'p = "\\"'), {"p": "\\"})
        self.assertEqual(loads(r'p = "a\\\""'), {"p": 'a\\"'})
        self.assertEqual(loads(r'p = "\\\\"'), {"p": "\\\\"})
        self.assertEqual(loads(r'p = "a\\"  # say "hi"'), {"p": "a\\"})
        self.assertEqual(loads(r'l = ["\\", "x\\"]'), {"l": ["\\", "x\\"]})

    def test_escaped_quote_then_more(self):
        self.assertEqual(loads(r'g = "\"q\" and \\"'), {"g": '"q" and \\'})

    def test_unterminated_with_escaped_quote(self):
        self.assertEqual(err_pos('a = 1\nx = "abc\\"\n'), (2, 5))
        self.assertEqual(err_pos('x = "abc\\\\\\"\n'), (1, 5))

    def test_bad_escape_position(self):
        with self.assertRaises(ConfError) as cm:
            loads('a = "ok\\\\"\nb = "x\\qy"\n')
        self.assertEqual((cm.exception.line, cm.exception.col, cm.exception.msg), (2, 7, "bad escape '\\q'"))

    def test_dumps_roundtrip(self):
        cfg = {"path": "C:\\data\\", "url": "http://x/#frag", "both": 'end\\"', "tab": "a\tb\\",
               "lst": ["#", "\\", '"'], "sec": {"k": "v # not a comment", "w": "\\"}}
        self.assertEqual(loads(dumps(cfg)), cfg)


class HiddenPositions(unittest.TestCase):
    def test_tokens_after_triple_string(self):
        toks = Lexer('m = """ab\ncd\nef""" \nk = 1\n').tokens()
        got = [(t.kind, t.line, t.col) for t in toks]
        self.assertEqual(got, [("KEY", 1, 1), ("PUNCT", 1, 3), ("STRING", 1, 5), ("NEWLINE", 3, 7), ("KEY", 4, 1),
                               ("PUNCT", 4, 3), ("NUMBER", 4, 5), ("NEWLINE", 4, 6), ("EOF", 5, 1)])

    def test_errors_after_triple_string(self):
        self.assertEqual(err_pos('x = """a\nb""" y\n'), (2, 6))
        self.assertEqual(err_pos('m = """\none\ntwo\n"""\nok = 1\nbad 2\n'), (6, 5))
        self.assertEqual(err_pos('m = """\n#x\n"""\n[s]\na = [1 2]\n'), (5, 8))
        self.assertEqual(err_pos('a = """x"""\nb = """\n\n\n"""\nc = @\n'), (6, 5))

    def test_unterminated_triple(self):
        self.assertEqual(err_pos('a = 1\nb = """\nabc\n'), (2, 5))

    def test_tab_counts_as_one_column(self):
        self.assertEqual(err_pos('\tx = 1 2\n'), (1, 8))


if __name__ == "__main__":
    unittest.main()
