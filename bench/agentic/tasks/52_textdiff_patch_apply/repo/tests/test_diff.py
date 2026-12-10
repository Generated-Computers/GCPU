import os
import unittest

from textdiff import split_lines, unified_diff

EX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples")


def read(name):
    with open(os.path.join(EX, name), encoding="utf-8", newline="") as f:
        return f.read()


class DiffTests(unittest.TestCase):
    def test_split_lines(self):
        self.assertEqual(split_lines("a\nb"), ["a\n", "b"])
        self.assertEqual(split_lines("a\n\n"), ["a\n", "\n"])
        self.assertEqual(split_lines(""), [])

    def test_equal(self):
        self.assertEqual(unified_diff("a\nb\n", "a\nb\n"), "")

    def test_example(self):
        got = unified_diff(read("greeting_old.txt"), read("greeting_new.txt"), "greeting_old.txt", "greeting_new.txt")
        self.assertEqual(got, read("greeting.patch"))

    def test_empty_old(self):
        self.assertEqual(unified_diff("", "a\nb\n"), "--- a\n+++ b\n@@ -0,0 +1,2 @@\n+a\n+b\n")

    def test_no_newline(self):
        self.assertEqual(unified_diff("x\ny", "x\ny\n"),
                         "--- a\n+++ b\n@@ -1,2 +1,2 @@\n x\n-y\n\\ No newline at end of file\n+y\n")

    def test_single_line_ranges(self):
        old = "".join("%d\n" % i for i in range(1, 11))
        new = old.replace("5\n", "five\n")
        self.assertEqual(unified_diff(old, new, context=0), "--- a\n+++ b\n@@ -5 +5 @@\n-5\n+five\n")
        new = old.replace("5\n", "5\nnew\n")
        self.assertEqual(unified_diff(old, new, context=0), "--- a\n+++ b\n@@ -5,0 +6 @@\n+new\n")


if __name__ == "__main__":
    unittest.main()
