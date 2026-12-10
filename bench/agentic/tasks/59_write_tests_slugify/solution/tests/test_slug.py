import unittest

from textkit import slugify, unique_slug


class TestSlugify(unittest.TestCase):
    def test_accents_folded_and_other_non_ascii_dropped(self):
        self.assertEqual(slugify("Crème Brûlée"), "creme-brulee")
        self.assertEqual(slugify("Ñandú en Señor"), "nandu-en-senor")
        self.assertEqual(slugify("Tokyo 東京 guide"), "tokyo-guide")

    def test_lowercase(self):
        self.assertEqual(slugify("HELLO World"), "hello-world")

    def test_runs_become_one_separator_and_ends_are_trimmed(self):
        self.assertEqual(slugify("  Hello,   World!  "), "hello-world")
        self.assertEqual(slugify("a -- b__c"), "a-b-c")
        self.assertEqual(slugify("...dots..."), "dots")
        self.assertEqual(slugify("Python 3.8 released"), "python-3-8-released")

    def test_custom_separator(self):
        self.assertEqual(slugify("a b", separator="_"), "a_b")
        self.assertEqual(slugify("  Hello,   World!  ", separator="_"), "hello_world")
        self.assertEqual(slugify("one two three", max_length=9, separator="+"), "one+two")

    def test_truncate_at_whole_words(self):
        self.assertEqual(slugify("The quick brown fox", max_length=12), "the-quick")
        self.assertEqual(slugify("The quick brown fox", max_length=15), "the-quick-brown")
        self.assertEqual(slugify("The quick brown fox", max_length=19), "the-quick-brown-fox")
        self.assertEqual(slugify("The quick brown fox", max_length=14), "the-quick")
        long_title = " ".join(["word"] * 20)
        s = slugify(long_title)
        self.assertLessEqual(len(s), 50)
        self.assertEqual(s, "-".join(["word"] * 10))

    def test_first_word_too_long_is_cut(self):
        self.assertEqual(slugify("Supercalifragilistic day", max_length=5), "super")

    def test_fallback(self):
        self.assertEqual(slugify("!!!"), "untitled")
        self.assertEqual(slugify(""), "untitled")
        self.assertEqual(slugify("日本語"), "untitled")

    def test_bad_max_length(self):
        with self.assertRaises(ValueError):
            slugify("x", max_length=0)
        with self.assertRaises(ValueError):
            slugify("x", max_length=-3)


class TestUniqueSlug(unittest.TestCase):
    def test_free_slug(self):
        self.assertEqual(unique_slug("Hello World", set()), "hello-world")
        self.assertEqual(unique_slug("Hello World", {"hello-world-2"}), "hello-world")

    def test_counter(self):
        self.assertEqual(unique_slug("Hello World", {"hello-world"}), "hello-world-2")
        self.assertEqual(unique_slug("Hello World", {"hello-world", "hello-world-2"}), "hello-world-3")
        taken = {"hello-world"} | {"hello-world-%d" % i for i in range(2, 11)}
        self.assertEqual(unique_slug("Hello World", taken), "hello-world-11")
        self.assertEqual(unique_slug("Hello World", {"hello_world"}, separator="_"), "hello_world_2")

    def test_never_longer_than_max_length(self):
        self.assertEqual(unique_slug("Hello World", {"hello-world"}, max_length=11), "hello-wor-2")
        self.assertEqual(unique_slug("ab cd", {"ab-cd"}, max_length=5), "ab-2")
        taken = {"hello-world"} | {"hello-wor-%d" % i for i in range(2, 10)}
        got = unique_slug("Hello World", taken, max_length=11)
        self.assertEqual(got, "hello-wo-10")
        self.assertLessEqual(len(got), 11)


if __name__ == "__main__":
    unittest.main()
