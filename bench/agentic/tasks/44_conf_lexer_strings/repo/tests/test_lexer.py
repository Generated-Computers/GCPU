import unittest

from confl import ConfError, Lexer


def kinds(text):
    return [(t.kind, t.value) for t in Lexer(text).tokens()]


class LexerTests(unittest.TestCase):
    def test_simple(self):
        self.assertEqual(kinds('a = "x"\n'), [("KEY", "a"), ("PUNCT", "="), ("STRING", "x"), ("NEWLINE", None),
                                              ("EOF", None)])

    def test_numbers_bools(self):
        self.assertEqual([v for k, v in kinds("1 -2 0.5 1e3 true false")[:-1]], [1, -2, 0.5, 1000.0, True, False])

    def test_escapes(self):
        self.assertEqual(Lexer(r'"a\tb\nc \"q\""').tokens()[0].value, 'a\tb\nc "q"')

    def test_raw_string(self):
        self.assertEqual(Lexer(r"'C:\temp'").tokens()[0].value, "C:\\temp")

    def test_comment(self):
        self.assertEqual(kinds("a = 1  # one"), [("KEY", "a"), ("PUNCT", "="), ("NUMBER", 1), ("EOF", None)])

    def test_positions(self):
        toks = Lexer('a = 1\n  bb = "x"').tokens()
        self.assertEqual([(t.line, t.col) for t in toks], [(1, 1), (1, 3), (1, 5), (1, 6), (2, 3), (2, 6), (2, 8),
                                                            (2, 11)])

    def test_unterminated(self):
        with self.assertRaises(ConfError) as cm:
            Lexer('x = "abc\n').tokens()
        self.assertEqual((cm.exception.line, cm.exception.col), (1, 5))

    def test_bad_escape(self):
        with self.assertRaises(ConfError) as cm:
            Lexer(r'x = "a\qb"').tokens()
        self.assertEqual(cm.exception.msg, "bad escape '\\q'")


if __name__ == "__main__":
    unittest.main()
