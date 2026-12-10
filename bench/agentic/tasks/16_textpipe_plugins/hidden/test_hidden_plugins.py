import contextlib
import io
import os
import tempfile
import unittest

import textpipe
from textpipe import TransformError, names, run
from textpipe.cli import main


def run_cli(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


class HiddenSlugify(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(run("  Hello, World! 2 \n", ["slugify"]), "hello-world-2\n")

    def test_lines_and_endings(self):
        self.assertEqual(run("Foo_Bar baz\r\n\n--x--\nA.B", ["slugify"]), "foo-bar-baz\r\n\nx\na-b")

    def test_non_ascii(self):
        self.assertEqual(run("Café Ünïcode 42\n", ["slugify"]), "caf-n-code-42\n")

    def test_no_args(self):
        with self.assertRaises(TransformError):
            run("x", ["slugify:1"])


class HiddenTruncate(unittest.TestCase):
    TEXT = "short\nexactly10c\nthis line is long\n"

    def test_default_suffix(self):
        self.assertEqual(run(self.TEXT, ["truncate:10"]), "short\nexactly10c\nthis li...\n")

    def test_custom_and_empty_suffix(self):
        self.assertEqual(run(self.TEXT, ["truncate:8:~"]), "short\nexactly~\nthis li~\n")
        self.assertEqual(run(self.TEXT, ["truncate:5:"]), "short\nexact\nthis \n")
        self.assertEqual(run("abcdef", ["truncate:4:>>"]), "ab>>")

    def test_endings_not_counted(self):
        self.assertEqual(run("abcd\r\nabcde\r\n", ["truncate:4:."]), "abcd\r\nabc.\r\n")

    def test_bad_length(self):
        for spec, bad in [("truncate:abc", "abc"), ("truncate:3", "3"), ("truncate:0:", "0"),
                          ("truncate:-5", "-5"), ("truncate:2:xy", "2"), ("truncate::", "")]:
            with self.assertRaises(TransformError) as cm:
                run("some text\n", [spec])
            self.assertEqual(str(cm.exception), "truncate: bad length %r" % bad)
        self.assertEqual(run("abc\n", ["truncate:1:"]), "a\n")

    def test_arg_count(self):
        for spec in ["truncate", "truncate:5:a:b"]:
            with self.assertRaises(TransformError):
                run("x", [spec])


class HiddenUniq(unittest.TestCase):
    def test_consecutive(self):
        self.assertEqual(run("a\na\nb\na\na\na\n", ["uniq"]), "a\nb\na\n")

    def test_ignores_ending(self):
        self.assertEqual(run("x\nx", ["uniq"]), "x\n")
        self.assertEqual(run("y\r\ny\n\n\nz\n", ["uniq"]), "y\r\n\nz\n")

    def test_case_sensitive(self):
        self.assertEqual(run("A\na\n", ["uniq"]), "A\na\n")


class HiddenRegistry(unittest.TestCase):
    def test_names(self):
        self.assertEqual(names(), sorted(["head", "lower", "replace", "slugify", "squeeze", "strip", "truncate",
                                          "uniq", "upper"]))

    def test_chain(self):
        text = "Release Notes\nrelease notes!\nAnother very long heading\n"
        self.assertEqual(run(text, ["slugify", "uniq", "truncate:12"]), "release-n...\nanother-v...\n")

    def test_cli(self):
        code, out, _ = run_cli(["--list"])
        self.assertEqual(code, 0)
        for n in ["slugify", "truncate", "uniq"]:
            self.assertIn(n, out.splitlines())
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "in.txt")
            with open(p, "w") as f:
                f.write("Hello World\nhello world\nGood Bye\n")
            self.assertEqual(run_cli(["-t", "slugify", "-t", "uniq", "-t", "truncate:6:", p]),
                             (0, "hello-\ngood-b\n", ""))
            self.assertEqual(run_cli(["-t", "truncate:x", p]), (2, "", "textpipe: truncate: bad length 'x'\n"))


if __name__ == "__main__":
    unittest.main()
