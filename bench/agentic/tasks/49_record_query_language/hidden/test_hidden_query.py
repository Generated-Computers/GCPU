import io
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout

from recq.cli import main
from recq.query import QueryError, compile_query
from recq.records import load_jsonl

DATA = os.path.join(os.getcwd(), "data", "users.jsonl")
RECS = load_jsonl(DATA)

EXTRA = [
    {"id": 101, "n": 41.0, "b": True, "s": "41", "l": [1], "o": {"k": 1}, "z": None},
    {"id": 102, "n": 1, "b": False, "s": "abc", "l": [], "o": {}, "z": 0},
    {"id": 103},
]


def ids(q, recs=RECS):
    pred = compile_query(q)
    return [r["id"] for r in recs if pred(r)]


class HiddenComparisons(unittest.TestCase):
    def test_string_eq(self):
        self.assertEqual(ids("role = admin"), [1, 3])
        self.assertEqual(ids("role='Admin'"), [10])
        self.assertEqual(ids('role = "dev"'), [2, 4, 6, 9])

    def test_numbers(self):
        self.assertEqual(ids("age >= 41"), [2, 3, 7, 8, 9, 10])
        self.assertEqual(ids("age = 28.5"), [4])
        self.assertEqual(ids("age<36"), [4])
        self.assertEqual(ids("age <= 36"), [1, 4])
        self.assertEqual(ids("age > -1 and age < 41"), [1, 4])
        self.assertEqual(ids("age = '72'"), [6])
        self.assertEqual(ids("age = 72"), [])

    def test_not_equal_and_missing(self):
        self.assertEqual(ids("active != true"), [2, 6, 9])
        self.assertEqual(ids("not active = true"), [2, 6, 7, 9])
        self.assertEqual(ids("age != 41"), [1, 3, 4, 5, 6, 7, 9, 10])
        self.assertEqual(ids("email != x"), [8])
        self.assertEqual(ids("not email = x"), list(range(1, 11)))

    def test_null_and_bool(self):
        self.assertEqual(ids("age = null"), [5])
        self.assertEqual(ids("active = false"), [2, 6, 9])
        self.assertEqual(ids("b = 1", EXTRA), [])
        self.assertEqual(ids("b = true", EXTRA), [101])
        self.assertEqual(ids("b > 0", EXTRA), [])
        self.assertEqual(ids("z = 0", EXTRA), [102])
        self.assertEqual(ids("z = false", EXTRA), [])
        self.assertEqual(ids("z = null", EXTRA), [101])
        self.assertEqual(ids("z != null", EXTRA), [102])

    def test_kinds(self):
        self.assertEqual(ids("n = 41", EXTRA), [101])
        self.assertEqual(ids("n = 1.0", EXTRA), [102])
        self.assertEqual(ids("s = 41", EXTRA), [])
        self.assertEqual(ids("s > 5", EXTRA), [])
        self.assertEqual(ids("s > 5x", EXTRA), [102])
        self.assertEqual(ids("s < abd", EXTRA), [101, 102])
        self.assertEqual(ids("l = 1", EXTRA), [])
        self.assertEqual(ids("l != 1", EXTRA), [101, 102])
        self.assertEqual(ids("o != x", EXTRA), [101, 102])
        self.assertEqual(ids("o.k = 1", EXTRA), [101])

    def test_contains(self):
        self.assertEqual(ids("address.city ~ bos"), [5, 7, 10])
        self.assertEqual(ids("name ~ 'LOVE'"), [1])
        self.assertEqual(ids("age ~ 7"), [])
        self.assertEqual(ids("name ~ '\"dmr\"'"), [9])
        self.assertEqual(ids("s ~ 4", EXTRA), [])
        self.assertEqual(ids("s ~ '4'", EXTRA), [101])

    def test_nested_and_bare_words(self):
        self.assertEqual(ids("address.city = Boston"), [5, 7])
        self.assertEqual(ids("address.zip = 2134"), [5])
        self.assertEqual(ids("address.zip = N1"), [1])
        self.assertEqual(ids("email = ken@example.com"), [8])
        self.assertEqual(ids("name = 'Ken O\\'Brien'"), [8])
        self.assertEqual(ids("name = \"Ken O'Brien\""), [8])


class HiddenLogic(unittest.TestCase):
    def test_precedence(self):
        self.assertEqual(ids("role = dev or role = admin and age > 50"), [2, 3, 4, 6, 9])
        self.assertEqual(ids("(role = dev or role = admin) and age > 50"), [3, 9])
        self.assertEqual(ids("not role = dev and active = true"), [1, 3, 5, 8, 10])
        self.assertEqual(ids("not (role = dev or role = admin)"), [5, 7, 8, 10])
        self.assertEqual(ids("not not role = lead"), [5, 7])
        self.assertEqual(ids("role = lead or role = ops or role = Admin"), [5, 7, 8, 10])
        self.assertEqual(ids("active = true and (age > 80 or age < 30) and not role = Admin"), [3, 4])

    def test_keywords_case_insensitive(self):
        self.assertEqual(ids("role = dev AND age > 50 Or role = ops"), [8, 9])
        self.assertEqual(ids("NOT active = true"), [2, 6, 7, 9])

    def test_whitespace_optional(self):
        self.assertEqual(ids("(role=dev)and(age>=70)"), [9])
        self.assertEqual(ids("  age!=41  "), [1, 3, 4, 5, 6, 7, 9, 10])


class HiddenErrors(unittest.TestCase):
    CASES = [
        ("age 5", "unexpected token '5' at position 4"),
        ("(age > 5", "unexpected end of query"),
        ("age > 5)", "unexpected token ')' at position 7"),
        ("", "unexpected end of query"),
        ("   ", "unexpected end of query"),
        ("age $ 5", "unexpected character '$' at position 4"),
        ("age ! 5", "unexpected character '!' at position 4"),
        ("name = 'abc", "unterminated string at position 7"),
        ("age > 5 6 $", "unexpected character '$' at position 10"),
        ("and x = 1", "unexpected token 'and' at position 0"),
        ("x = 1 OR", "unexpected end of query"),
        ("x = (1)", "unexpected token '(' at position 4"),
        ("42 = x", "unexpected token '42' at position 0"),
        ('name = "x" "y"', "unexpected token '\"y\"' at position 11"),
        ("role = AND", "unexpected token 'AND' at position 7"),
        ("a..b = 1", "unexpected token 'a..b' at position 0"),
        ("age >", "unexpected end of query"),
        ("not", "unexpected end of query"),
        ("age > > 5", "unexpected token '>' at position 6"),
    ]

    def test_messages(self):
        for q, msg in self.CASES:
            with self.assertRaises(QueryError, msg=q) as cm:
                compile_query(q)
            self.assertEqual(str(cm.exception), msg, q)

    def test_is_value_error(self):
        self.assertTrue(issubclass(QueryError, ValueError))


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            rc = main([DATA] + list(argv))
        except SystemExit as e:
            rc = e.code
    return rc, out.getvalue(), err.getvalue()


class HiddenCli(unittest.TestCase):
    def test_where(self):
        rc, out, err = run("--where", "(role = dev or role = admin) and age > 50", "--fields", "id,name")
        self.assertEqual((rc, err), (0, ""))
        self.assertEqual([json.loads(l)["id"] for l in out.splitlines()], [3, 9])

    def test_where_with_eq_sort_limit(self):
        rc, out, err = run("--where", "age >= 40", "--eq", "role=dev", "--sort", "age", "--limit", "2",
                           "--fields", "id")
        self.assertEqual((rc, out), (0, '{"id": 2}\n{"id": 9}\n'))

    def test_bad_query(self):
        rc, out, err = run("--where", "age >")
        self.assertEqual((rc, out, err), (2, "", "error: unexpected end of query\n"))


if __name__ == "__main__":
    unittest.main()
