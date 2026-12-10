import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta

from cronlite import CronError, next_runs, parse
from cronlite.cli import main

D = datetime
AFTER = D(2025, 1, 10, 17, 7)          # a Friday


def runs(expr, n=4, after=AFTER):
    return next_runs(expr, after, n)


def brute(expr_sets, start, n):
    """Brute force over minutes with explicit sets (minute, hour, dom, month, dow, either)."""
    mins, hours, doms, months, dows, either = expr_sets
    out = []
    t = start.replace(second=0, microsecond=0) + timedelta(minutes=1)
    while len(out) < n:
        wd = (t.weekday() + 1) % 7
        dm, wm = t.day in doms, wd in dows
        day_ok = (dm or wm) if either else (dm and wm)
        if t.minute in mins and t.hour in hours and t.month in months and day_ok:
            out.append(t)
        t += timedelta(minutes=1)
    return out


class Syntax(unittest.TestCase):
    def test_steps(self):
        self.assertEqual(runs("*/15 * * * *"), [D(2025, 1, 10, 17, 15), D(2025, 1, 10, 17, 30),
                                                 D(2025, 1, 10, 17, 45), D(2025, 1, 10, 18, 0)])
        self.assertEqual(runs("10-50/20 9 * * *"), [D(2025, 1, 11, 9, 10), D(2025, 1, 11, 9, 30),
                                                     D(2025, 1, 11, 9, 50), D(2025, 1, 12, 9, 10)])
        self.assertEqual(runs("0 */6 * * *", 3), [D(2025, 1, 10, 18, 0), D(2025, 1, 11, 0, 0), D(2025, 1, 11, 6, 0)])
        self.assertEqual(runs("0 0 */10 * *", 4), [D(2025, 1, 11), D(2025, 1, 21), D(2025, 1, 31), D(2025, 2, 1)])

    def test_lists_and_ranges(self):
        self.assertEqual(runs("5,35 8-9 * * *", 5), [D(2025, 1, 11, 8, 5), D(2025, 1, 11, 8, 35),
                                                      D(2025, 1, 11, 9, 5), D(2025, 1, 11, 9, 35),
                                                      D(2025, 1, 12, 8, 5)])
        self.assertEqual(runs("0 0 1,15 * *", 3), [D(2025, 1, 15), D(2025, 2, 1), D(2025, 2, 15)])
        self.assertEqual(runs("0 12 1-2,20-21/1 3 *", 5), [D(2025, 3, 1, 12), D(2025, 3, 2, 12), D(2025, 3, 20, 12),
                                                            D(2025, 3, 21, 12), D(2026, 3, 1, 12)])
        s = parse("1-3,7,50-59/3 * * * *")
        self.assertEqual(sorted(s.minutes), [1, 2, 3, 7, 50, 53, 56, 59])

    def test_names(self):
        self.assertEqual(runs("0 9 * * mon-fri", 3), [D(2025, 1, 13, 9), D(2025, 1, 14, 9), D(2025, 1, 15, 9)])
        self.assertEqual(runs("0 9 * * MON,Wed,fri", 3), [D(2025, 1, 13, 9), D(2025, 1, 15, 9), D(2025, 1, 17, 9)])
        self.assertEqual(runs("0 12 1 jan-mar,DEC *", 4), [D(2025, 2, 1, 12), D(2025, 3, 1, 12), D(2025, 12, 1, 12),
                                                            D(2026, 1, 1, 12)])
        self.assertEqual(runs("30 6 * Jun sun", 2), [D(2025, 6, 1, 6, 30), D(2025, 6, 8, 6, 30)])
        self.assertEqual(runs("0 0 * * tue-sat/2", 4), [D(2025, 1, 11), D(2025, 1, 14), D(2025, 1, 16), D(2025, 1, 18)])

    def test_sunday_seven(self):
        self.assertEqual(runs("0 0 * * 5-7", 4), [D(2025, 1, 11), D(2025, 1, 12), D(2025, 1, 17), D(2025, 1, 18)])
        self.assertEqual(runs("0 8 * * 7", 2), [D(2025, 1, 12, 8), D(2025, 1, 19, 8)])
        self.assertEqual(runs("0 8 * * 0,7", 2), [D(2025, 1, 12, 8), D(2025, 1, 19, 8)])
        self.assertTrue(parse("* * * * 7").matches(D(2025, 1, 12, 3, 3)))
        self.assertFalse(parse("* * * * 7").matches(D(2025, 1, 13, 3, 3)))

    def test_macros(self):
        self.assertEqual(runs("@hourly", 2), [D(2025, 1, 10, 18), D(2025, 1, 10, 19)])
        self.assertEqual(runs("@daily", 1), [D(2025, 1, 11)])
        self.assertEqual(runs("@midnight", 1), [D(2025, 1, 11)])
        self.assertEqual(runs("@weekly", 2), [D(2025, 1, 12), D(2025, 1, 19)])
        self.assertEqual(runs("@monthly", 2), [D(2025, 2, 1), D(2025, 3, 1)])
        self.assertEqual(runs("@yearly", 2), [D(2026, 1, 1), D(2027, 1, 1)])
        self.assertEqual(runs("@annually", 1), [D(2026, 1, 1)])


class DayRule(unittest.TestCase):
    def test_either_when_both_restricted(self):
        self.assertEqual(runs("0 0 13 * fri", 4), [D(2025, 1, 13), D(2025, 1, 17), D(2025, 1, 24), D(2025, 1, 31)])
        self.assertTrue(parse("0 0 13 * fri").matches(D(2025, 1, 13)))
        self.assertTrue(parse("0 0 13 * fri").matches(D(2025, 1, 17)))
        self.assertFalse(parse("0 0 13 * fri").matches(D(2025, 1, 14)))

    def test_either_numeric(self):
        self.assertEqual(runs("0 0 1 * 1", 3), [D(2025, 1, 13), D(2025, 1, 20), D(2025, 1, 27)])
        self.assertEqual(runs("0 0 1 * 1", 6)[3:], [D(2025, 2, 1), D(2025, 2, 3), D(2025, 2, 10)])

    def test_only_one_restricted(self):
        self.assertEqual(runs("0 0 13 * *", 2), [D(2025, 1, 13), D(2025, 2, 13)])
        self.assertEqual(runs("0 0 * * fri", 2), [D(2025, 1, 17), D(2025, 1, 24)])

    def test_month_still_applies(self):
        self.assertEqual(runs("0 0 30 feb mon", 3), [D(2025, 2, 3), D(2025, 2, 10), D(2025, 2, 17)])
        self.assertEqual(runs("0 0 29 2 *", 2), [D(2028, 2, 29), D(2032, 2, 29)])
        with self.assertRaises(CronError):
            next_runs("0 0 30 2 *", AFTER)

    def test_against_brute_force(self):
        cases = [
            ("*/7 3-4 10-12 * mon,thu", (set(range(0, 60, 7)), {3, 4}, {10, 11, 12}, set(range(1, 13)), {1, 4}, True)),
            ("15 */5 * 2-3 sat,sun", ({15}, {0, 5, 10, 15, 20}, set(range(1, 32)), {2, 3}, {6, 0}, False)),
            ("0 1 2-31/10 * 2-3", ({0}, {1}, {2, 12, 22}, set(range(1, 13)), {2, 3}, True)),
        ]
        for expr, sets in cases:
            self.assertEqual(next_runs(expr, AFTER, 25), brute(sets, AFTER, 25), expr)


class Errors(unittest.TestCase):
    def check(self, expr, msg):
        with self.assertRaises(CronError) as cm:
            parse(expr)
        self.assertEqual(str(cm.exception), msg)

    def test_invalid_fields(self):
        self.check("5,61 * * * *", "invalid minute field: '5,61'")
        self.check("* 5-1 * * *", "invalid hour field: '5-1'")
        self.check("*/0 * * * *", "invalid minute field: '*/0'")
        self.check("*/x * * * *", "invalid minute field: '*/x'")
        self.check("5/10 * * * *", "invalid minute field: '5/10'")
        self.check("1,,2 * * * *", "invalid minute field: '1,,2'")
        self.check("* * 1-32 * *", "invalid day-of-month field: '1-32'")
        self.check("* * * mon *", "invalid month field: 'mon'")
        self.check("* * * * jan", "invalid day-of-week field: 'jan'")
        self.check("* * * * 8", "invalid day-of-week field: '8'")
        self.check("* * * * mon-", "invalid day-of-week field: 'mon-'")
        self.check("* * * foo *", "invalid month field: 'foo'")
        self.check("* * * 0 *", "invalid month field: '0'")
        self.check("1, * * * *", "invalid minute field: '1,'")

    def test_macro_errors(self):
        self.check("@reboot", "unknown macro '@reboot'")
        self.check("* * *", "expected 5 fields, got 3")


class Cli(unittest.TestCase):
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = main(list(argv))
        return rc, out.getvalue(), err.getvalue()

    def test_cli(self):
        self.assertEqual(self.run_cli("next", "0 9 * * mon-fri", "--after", "2025-01-10 17:07", "-n", "2"),
                         (0, "2025-01-13 09:00 Mon\n2025-01-14 09:00 Tue\n", ""))
        self.assertEqual(self.run_cli("next", "@weekly", "--after", "2025-01-10 17:07", "-n", "1"),
                         (0, "2025-01-12 00:00 Sun\n", ""))
        self.assertEqual(self.run_cli("next", "0 0 * * 8", "--after", "2025-01-10 17:07"),
                         (2, "", "error: invalid day-of-week field: '8'\n"))


if __name__ == "__main__":
    unittest.main()
