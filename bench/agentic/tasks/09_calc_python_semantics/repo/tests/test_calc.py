import unittest

from calc import CalcError, ParseError, evaluate, parse
from calc.lexer import tokenize
from calc.nodes import BinOp, Num


class TestLexer(unittest.TestCase):
    def test_tokens(self):
        kinds = [(t.kind, t.value) for t in tokenize("3.5*(x+12)")]
        self.assertEqual(kinds, [("number", 3.5), ("op", "*"), ("op", "("), ("name", "x"), ("op", "+"),
                                 ("number", 12), ("op", ")"), ("eof", None)])

    def test_bad_char(self):
        with self.assertRaises(ParseError):
            tokenize("2 $ 3")


class TestParser(unittest.TestCase):
    def test_precedence(self):
        self.assertEqual(parse("1 + 2 * 3"), BinOp("+", Num(1), BinOp("*", Num(2), Num(3))))

    def test_errors(self):
        for bad in ("", "1 +", "(1", "1 2", "f(1,"):
            with self.assertRaises(ParseError):
                parse(bad)


class TestEvaluate(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(evaluate("2 * (3 + 4)"), 14)
        self.assertEqual(evaluate("10 / 4"), 2.5)
        self.assertEqual(evaluate("7 // 2"), 3)
        self.assertEqual(evaluate("2 ** 10"), 1024)
        self.assertEqual(evaluate("-3 + 5"), 2)

    def test_variables_functions(self):
        self.assertEqual(evaluate("max(x, 10) / 4", {"x": 12}), 3.0)
        self.assertEqual(evaluate("hypot(3, 4)"), 5.0)
        self.assertAlmostEqual(evaluate("2 * pi"), 6.283185307179586)

    def test_errors(self):
        with self.assertRaises(CalcError):
            evaluate("1 / 0")
        with self.assertRaises(CalcError):
            evaluate("nope + 1")
        with self.assertRaises(CalcError):
            evaluate("sqrt(1, 2)")


if __name__ == "__main__":
    unittest.main()
