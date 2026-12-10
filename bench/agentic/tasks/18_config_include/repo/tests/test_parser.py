import unittest

from confini import ConfigError, parse_string


class TestParser(unittest.TestCase):
    def test_types(self):
        cfg = parse_string('[a]\ni = 42\nf = 2.5\nb = Yes\ns = hello world ; note\nq = "x \\"y\\" ; z"\nn = -7\n')
        self.assertEqual(cfg, {"a": {"i": 42, "f": 2.5, "b": True, "s": "hello world", "q": 'x "y" ; z', "n": -7}})

    def test_merge_sections_and_override(self):
        cfg = parse_string("[a]\nx = 1\n[b]\ny = 2\n[a]\nx = 3\nz = 4\n")
        self.assertEqual(cfg, {"a": {"x": 3, "z": 4}, "b": {"y": 2}})

    def test_comments_and_blank(self):
        self.assertEqual(parse_string("# c\n; c\n\n[s]\n  k=v  \n"), {"s": {"k": "v"}})

    def test_errors(self):
        cases = [("k = 1\n", "cfg:1: key outside of a section"),
                 ("[s]\njunk\n", "cfg:2: expected 'key = value'"),
                 ("[s]\n\n[bad name]\n", "cfg:3: bad section header"),
                 ('[s]\nk = "open\n', "cfg:2: unterminated string")]
        for text, msg in cases:
            with self.assertRaises(ConfigError) as cm:
                parse_string(text, source="cfg")
            self.assertEqual(str(cm.exception), msg)


if __name__ == "__main__":
    unittest.main()
