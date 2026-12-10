import datetime
import os
import subprocess
import sys
import tempfile
import unittest

from workdays import BusinessCalendar, observed_date, parse_holidays

D = datetime.date
ONE = datetime.timedelta(days=1)
WS = os.getcwd()
US2024 = os.path.join(WS, "examples", "us-2024.txt")


def us_calendar(observed=False):
    with open(US2024) as fh:
        return BusinessCalendar(parse_holidays(fh.read(), observed=observed))


def days(start, end):
    d = start
    while d <= end:
        yield d
        d += ONE


class HiddenAdd(unittest.TestCase):
    def setUp(self):
        self.cal = BusinessCalendar()

    def test_examples(self):
        a = self.cal.add_business_days
        self.assertEqual(a(D(2024, 3, 1), 1), D(2024, 3, 4))
        self.assertEqual(a(D(2024, 3, 2), 1), D(2024, 3, 4))
        self.assertEqual(a(D(2024, 3, 3), 1), D(2024, 3, 4))
        self.assertEqual(a(D(2024, 3, 2), 0), D(2024, 3, 4))
        self.assertEqual(a(D(2024, 3, 3), 0), D(2024, 3, 4))
        self.assertEqual(a(D(2024, 3, 4), 0), D(2024, 3, 4))
        self.assertEqual(a(D(2024, 3, 4), -1), D(2024, 3, 1))
        self.assertEqual(a(D(2024, 3, 3), -1), D(2024, 3, 1))
        self.assertEqual(a(D(2024, 3, 2), -1), D(2024, 3, 1))
        self.assertEqual(a(D(2024, 3, 13), -5), D(2024, 3, 6))
        self.assertEqual(a(D(2024, 3, 2), -6), D(2024, 2, 23))

    def test_with_holidays(self):
        cal = us_calendar()
        self.assertEqual(cal.add_business_days(D(2024, 7, 5), -1), D(2024, 7, 3))
        self.assertEqual(cal.add_business_days(D(2024, 7, 4), 0), D(2024, 7, 5))
        self.assertEqual(cal.add_business_days(D(2024, 7, 4), -1), D(2024, 7, 3))
        self.assertEqual(cal.add_business_days(D(2024, 12, 23), 2), D(2024, 12, 26))
        self.assertEqual(cal.add_business_days(D(2024, 12, 26), -2), D(2024, 12, 23))
        self.assertEqual(cal.add_business_days(D(2024, 1, 16), -1), D(2024, 1, 12))

    def test_results_are_business_days(self):
        cal = us_calendar()
        for d in days(D(2024, 1, 1), D(2024, 12, 31)):
            for n in (-3, -1, 0, 1, 3):
                r = cal.add_business_days(d, n)
                self.assertTrue(cal.is_business_day(r), (d, n, r))
                if n > 0:
                    self.assertGreater(r, d)
                elif n < 0:
                    self.assertLess(r, d)
                else:
                    self.assertGreaterEqual(r, d)


class HiddenBetween(unittest.TestCase):
    def test_examples(self):
        b = BusinessCalendar().business_days_between
        self.assertEqual(b(D(2024, 3, 4), D(2024, 3, 11)), 5)
        self.assertEqual(b(D(2024, 3, 11), D(2024, 3, 4)), -5)
        self.assertEqual(b(D(2024, 3, 1), D(2024, 3, 4)), 1)
        self.assertEqual(b(D(2024, 3, 4), D(2024, 3, 1)), -1)
        self.assertEqual(b(D(2024, 3, 2), D(2024, 3, 4)), 0)
        self.assertEqual(b(D(2024, 3, 4), D(2024, 3, 4)), 0)
        self.assertEqual(b(D(2024, 3, 2), D(2024, 3, 9)), 5)

    def test_brute_force(self):
        cal = us_calendar(observed=True)
        all_days = list(days(D(2024, 6, 1), D(2024, 8, 15)))
        for i, s in enumerate(all_days[::3]):
            for e in all_days[::5]:
                lo, hi = min(s, e), max(s, e)
                n = sum(1 for d in days(lo, hi - ONE) if cal.is_business_day(d)) if hi > lo else 0
                self.assertEqual(cal.business_days_between(s, e), n if s <= e else -n, (s, e))

    def test_round_trip_invariant(self):
        cal = us_calendar(observed=True)
        for d in days(D(2024, 1, 1), D(2024, 12, 31)):
            if not cal.is_business_day(d):
                continue
            for n in range(-12, 13):
                self.assertEqual(cal.business_days_between(d, cal.add_business_days(d, n)), n, (d, n))

    def test_month(self):
        cal = BusinessCalendar()
        self.assertEqual(cal.business_days_in_month(2024, 3), 21)
        self.assertEqual(cal.business_days_in_month(2024, 6), 20)
        self.assertEqual(cal.business_days_in_month(2024, 12), 22)
        self.assertEqual(us_calendar().business_days_in_month(2024, 7), 22)


class HiddenObserved(unittest.TestCase):
    def test_observed_date(self):
        self.assertEqual(observed_date(D(2021, 12, 25)), D(2021, 12, 24))
        self.assertEqual(observed_date(D(2022, 12, 25)), D(2022, 12, 26))
        self.assertEqual(observed_date(D(2024, 1, 1)), D(2024, 1, 1))
        self.assertEqual(observed_date(D(2024, 7, 4)), D(2024, 7, 4))

    def test_parse_observed(self):
        text = "2021-12-25 Christmas\n2022-12-25 Christmas\n2021-07-04 Independence Day\n2024-01-01 New Year\n"
        got = parse_holidays(text, observed=True)
        self.assertEqual(set(got), {D(2021, 12, 25), D(2021, 12, 24), D(2022, 12, 25), D(2022, 12, 26),
                                    D(2021, 7, 4), D(2021, 7, 5), D(2024, 1, 1)})
        self.assertEqual(got[D(2022, 12, 26)], "Christmas (observed)")
        self.assertEqual(set(parse_holidays(text)), {D(2021, 12, 25), D(2022, 12, 25), D(2021, 7, 4), D(2024, 1, 1)})


class HiddenCli(unittest.TestCase):
    def run_cli(self, *args):
        p = subprocess.run([sys.executable, "-m", "workdays"] + list(args), cwd=WS, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        return p.stdout.strip()

    def test_cli(self):
        self.assertEqual(self.run_cli("add", "2024-03-04", "-1"), "2024-03-01")
        self.assertEqual(self.run_cli("add", "2024-03-02", "0"), "2024-03-04")
        self.assertEqual(self.run_cli("between", "2024-03-11", "2024-03-04"), "-5")
        fd, path = tempfile.mkstemp(suffix=".txt")
        os.close(fd)
        try:
            with open(path, "w") as fh:
                fh.write("2022-12-25 Christmas\n")
            self.assertEqual(self.run_cli("add", "2022-12-23", "1", "--holidays", path, "--observed"), "2022-12-27")
            self.assertEqual(self.run_cli("between", "2022-12-23", "2022-12-28", "--holidays", path, "--observed"), "2")
        finally:
            os.remove(path)


if __name__ == "__main__":
    unittest.main()
