import datetime
import os
import subprocess
import sys
import unittest

from sensorlog import ParseError, parse_row, parse_timestamp, parse_value

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(HERE)
UTC = datetime.timezone.utc


def run_import(path):
    p = subprocess.run([sys.executable, "-m", "sensorlog", "import", path], cwd=WS, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, universal_newlines=True, timeout=60)
    return p.returncode, p.stdout, p.stderr


def expected(name):
    with open(os.path.join(HERE, name)) as f:
        return f.read()


class HiddenCli(unittest.TestCase):
    maxDiff = None

    def test_readings_csv(self):
        rc, out, err = run_import("data/readings.csv")
        self.assertEqual(rc, 0, err[-1500:])
        self.assertEqual(err, expected("readings.expected.err"))
        self.assertEqual(out, expected("readings.expected.out"))

    def test_edge_cases(self):
        rc, out, err = run_import(os.path.join(HERE, "edge.csv"))
        self.assertEqual(rc, 0, err[-1500:])
        self.assertEqual(err, expected("edge.expected.err"))
        self.assertEqual(out, expected("edge.expected.out"))


class HiddenParse(unittest.TestCase):
    def test_timestamps(self):
        D = datetime.datetime
        cases = {"2024-03-01T10:00:00Z": D(2024, 3, 1, 10, 0, tzinfo=UTC),
                 "2024-03-01T10:00:00.250Z": D(2024, 3, 1, 10, 0, 0, 250000, tzinfo=UTC),
                 "2024-03-01T10:00:00.5Z": D(2024, 3, 1, 10, 0, 0, 500000, tzinfo=UTC),
                 "2024-03-01 09:30:00-02:30": D(2024, 3, 1, 12, 0, tzinfo=UTC),
                 "2024-03-01T00:15:00+05:45": D(2024, 2, 29, 18, 30, tzinfo=UTC),
                 "2024-03-01T10:00:00.123456": D(2024, 3, 1, 10, 0, 0, 123456, tzinfo=UTC)}
        for text, want in cases.items():
            got = parse_timestamp(text)
            self.assertEqual(got, want, text)
            self.assertEqual(got.utcoffset(), datetime.timedelta(0), text)

    def test_bad_timestamps(self):
        for text in ["2024-03-01T10:00", "2024-03-01", "2024-03-01T10:00:00+0100", "2024-02-30T10:00:00Z",
                     "2024-03-01T10:00:00.1234567Z", "yesterday", "", "2024-03-01T24:00:00Z"]:
            with self.assertRaises(ParseError, msg=text):
                parse_timestamp(text)

    def test_values(self):
        cases = {"12.5": 12.5, "12,5": 12.5, "-0,75": -0.75, "7": 7.0, " 7 ": 7.0, "+3.25": 3.25, "-12": -12.0}
        for text, want in cases.items():
            self.assertEqual(parse_value(text), want, text)

    def test_bad_values(self):
        for text in ["", "  ", "n/a", "NaN", "nan", "inf", "-Infinity", "1e3", "1,234.5", "1.234,5", "1.2.3", "-",
                     "12 5", "0x10"]:
            with self.assertRaises(ParseError, msg=text):
                parse_value(text)

    def test_row_reasons(self):
        def reason(fields):
            with self.assertRaises(ParseError) as cm:
                parse_row(fields)
            return str(cm.exception)
        self.assertEqual(reason(["2024-03-01T10:00:00Z", "a", "21", "4"]), "wrong number of columns")
        self.assertEqual(reason(["bogus", "", "x"]), "bad timestamp 'bogus'")
        self.assertEqual(reason(["2024-03-01T10:00:00Z", " ", "x"]), "missing sensor")
        self.assertEqual(reason(["2024-03-01T10:00:00Z", "a", " n/a "]), "bad value ' n/a '")
        self.assertEqual(reason(["2024-03-01T10:00:00Z", "a", ""]), "bad value ''")


if __name__ == "__main__":
    unittest.main()
