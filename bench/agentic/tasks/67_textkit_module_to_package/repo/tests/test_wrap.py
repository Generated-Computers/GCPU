import unittest

from textkit.slugify import slugify
from textkit.wrap import indent_block, wrap_text


class Wrap(unittest.TestCase):
    def test_wrap(self):
        self.assertEqual(wrap_text("the quick brown fox jumps", 10), ["the quick", "brown fox", "jumps"])

    def test_wrap_ansi(self):
        self.assertEqual(wrap_text("\x1b[1mbold\x1b[0m word", 9), ["\x1b[1mbold\x1b[0m word"])

    def test_indent(self):
        self.assertEqual(wrap_text("aa bb cc", 6, indent="> "), ["> aa", "> bb", "> cc"])
        self.assertEqual(indent_block("a\n\nb", "  "), "  a\n\n  b")


class Slug(unittest.TestCase):
    def test_slugify(self):
        self.assertEqual(slugify("Hello, Wörld!"), "hello-world")
        self.assertEqual(slugify("one two three", max_len=8), "one-two")


if __name__ == "__main__":
    unittest.main()
