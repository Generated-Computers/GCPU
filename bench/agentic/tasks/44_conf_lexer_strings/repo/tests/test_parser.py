import unittest

from confl import ConfError, dumps, loads


class ParserTests(unittest.TestCase):
    def test_sections_and_lists(self):
        text = 'name = "x"\ntags = ["a",\n  "b",]\n\n[db]\nport = 5432\n'
        self.assertEqual(loads(text), {"name": "x", "tags": ["a", "b"], "db": {"port": 5432}})

    def test_triple_string(self):
        self.assertEqual(loads('motd = """\nhello\nworld\n"""\n'), {"motd": "hello\nworld\n"})

    def test_errors(self):
        for text, pos in [("a = \n", (1, 5)), ("a 1\n", (1, 3)), ("a = 1 2\n", (1, 7)), ("a = 1\na = 2\n", (2, 1)),
                          ("[s]\n[s]\n", (2, 2)), ("a = [1 2]\n", (1, 8))]:
            with self.assertRaises(ConfError) as cm:
                loads(text)
            self.assertEqual((cm.exception.line, cm.exception.col), pos, text)

    def test_dump_roundtrip(self):
        cfg = {"a": "x\ny", "b": [1, 2.5, True], "s": {"k": 'say "hi"'}}
        self.assertEqual(loads(dumps(cfg)), cfg)


if __name__ == "__main__":
    unittest.main()
