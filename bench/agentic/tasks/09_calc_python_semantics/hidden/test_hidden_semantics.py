import os
import subprocess
import sys
import unittest

from calc import CalcError, evaluate

PRECEDENCE = [
    "-2 ** 2", "2 ** -1", "2 ** 3 ** 2", "-2 ** -2", "(-2) ** 2", "--3", "+-+3", "- - - 4",
    "-(2 + 3) * 2", "4 - -1", "2 * -3", "2 * -3 ** 2", "-2 ** 2 * 3", "10 - 2 - 3", "100 / 10 / 5",
    "2 ** 2 ** 0", "-3 ** 2 ** -1", "-(-2) ** 2", "(1 + 2) * -(3 - 5) ** 3", "2 ** -2 ** 2",
    "1 - 2 ** 2 * -3 + 4", "8 / -2 / 2", "3 * -2 ** 2", "(2 ** 3) ** 2", "2 ** +3", "-1 ** 0.5",
]
DIVISION = [
    "-7 // 2", "7 // -2", "7 // 2", "-8 // -3", "7.5 // 2", "-7.5 // 2", "-1 // 3",
    "-7 % 3", "7 % -3", "7 % 3", "-8 % -3", "-7.5 % 2", "-1 % 3", "5.5 % -2",
    "-7 // 2 * 2 + -7 % 2", "2 + 3 * 4 ** 2 // 5 % 3 - -1", "-2 ** 2 // 3", "-(7 // 2)", "-7 % 3 ** 2",
]
LITERALS = [
    "1e-3 * 2", "1.5e+2", "2E3 + 1", ".5e1", "3e0", "1e-3", "2.5E-4 * 4", "1e+2 // 3", "-1e-1", "7e-1 - 1e-1",
    "12.", "0.25 ** -1",
]


class HiddenSemantics(unittest.TestCase):
    def check(self, exprs):
        for expr in exprs:
            want = eval(expr)
            got = evaluate(expr)
            self.assertEqual(got, want, "%s: got %r, want %r" % (expr, got, want))

    def test_unary_and_power(self):
        self.check(PRECEDENCE)

    def test_floor_division_and_modulo(self):
        self.check(DIVISION)

    def test_scientific_literals(self):
        self.check(LITERALS)

    def test_variables_and_functions(self):
        self.assertEqual(evaluate("-x ** 2", {"x": 3}), -9)
        self.assertEqual(evaluate("x // -y", {"x": 7, "y": 2}), -4)
        self.assertEqual(evaluate("x % y", {"x": -7, "y": 3}), 2)
        self.assertEqual(evaluate("max(-2 ** 2, -3)"), -3)
        self.assertEqual(evaluate("abs(-7 % -3) + min(1e-1, 2)"), 1.1)
        self.assertEqual(evaluate("e ** 0"), 1.0)
        self.assertEqual(evaluate("2*-e"), 2 * -2.718281828459045)

    def test_errors(self):
        for bad in ("7 // 0", "7 % 0", "1 / 0", "0 ** -1", "7.5 % 0.0", "2 **", "1e", "2 +* 3", "(1"):
            with self.assertRaises(CalcError, msg=bad):
                evaluate(bad)

    def test_cli(self):
        def run(*args):
            p = subprocess.run([sys.executable, "-m", "calc"] + list(args), cwd=os.getcwd(),
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
            return p.returncode, p.stdout.strip()
        self.assertEqual(run("2 ** 3 ** 2"), (0, "512"))
        self.assertEqual(run("-D", "x=7", "--", "-x // 2"), (0, "-4"))
        self.assertEqual(run("1e-3 * 2"), (0, "0.002"))


if __name__ == "__main__":
    unittest.main()
