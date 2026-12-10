import io
import os
import unittest
from contextlib import redirect_stdout
from datetime import date, datetime, timedelta, timezone

from meetings import agenda, format_dt, format_offset, parse_line, parse_offset, read_meetings, to_offset
from meetings.__main__ import main

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "team.txt")


def tz(minutes):
    return timezone(timedelta(minutes=minutes))


class HiddenOffsets(unittest.TestCase):
    def test_parse_negative_with_minutes(self):
        self.assertEqual(parse_offset("-03:30"), tz(-210))
        self.assertEqual(parse_offset("-0330"), tz(-210))
        self.assertEqual(parse_offset("-00:30"), tz(-30))
        self.assertEqual(parse_offset("-09:30"), tz(-570))
        self.assertEqual(parse_offset("-23:59"), tz(-1439))
        self.assertEqual(parse_offset("-09"), tz(-540))
        self.assertEqual(parse_offset("+00:30"), tz(30))

    def test_format_negative_with_minutes(self):
        self.assertEqual(format_offset(timedelta(minutes=-210)), "-03:30")
        self.assertEqual(format_offset(tz(-30)), "-00:30")
        self.assertEqual(format_offset(timedelta(hours=-23, minutes=-59)), "-23:59")
        self.assertEqual(format_offset(timedelta(hours=-9, minutes=-30)), "-09:30")
        self.assertEqual(format_offset(timedelta(0)), "+00:00")

    def test_roundtrip(self):
        for s, norm in [("-0930", "-09:30"), ("-00:30", "-00:30"), ("+05:45", "+05:45"), ("-03", "-03:00"),
                        ("Z", "+00:00"), ("-12:45", "-12:45")]:
            self.assertEqual(format_offset(parse_offset(s)), norm)


class HiddenConvert(unittest.TestCase):
    def test_same_instant(self):
        m = parse_line("2024-03-04 09:00 -03:30 | 30 | Standup")
        self.assertEqual(format_dt(m.start), "2024-03-04 09:00 -03:30")
        self.assertEqual(m.start, datetime(2024, 3, 4, 12, 30, tzinfo=timezone.utc))
        self.assertEqual(format_dt(to_offset(m.start, "Z")), "2024-03-04 12:30 +00:00")
        self.assertEqual(format_dt(to_offset(m.start, "+05:45")), "2024-03-04 18:15 +05:45")
        self.assertEqual(format_dt(to_offset(m.start, parse_offset("-09:30"))), "2024-03-04 03:00 -09:30")

    def test_crossing_dates(self):
        m = parse_line("2024-03-05 01:00 +05:30 | 30 | Sync")
        self.assertEqual(format_dt(to_offset(m.start, "-00:30")), "2024-03-04 19:00 -00:30")
        back = to_offset(to_offset(m.start, "-03:30"), "+05:30")
        self.assertEqual(format_dt(back), "2024-03-05 01:00 +05:30")
        self.assertEqual(to_offset(m.start, "-11:00"), m.start)


class HiddenAgenda(unittest.TestCase):
    def setUp(self):
        self.ms = read_meetings(DATA)

    def test_kathmandu(self):
        self.assertEqual(agenda(self.ms, date(2024, 3, 5), "+05:45"), [
            "01:15-01:45 Bangalore sync",
            "05:15-05:45 Ops handover",
            "07:45-08:45 Release check",
            "08:15-09:00 Design review",
            "14:45-15:45 Planning",
        ])

    def test_st_johns(self):
        self.assertEqual(agenda(self.ms, date(2024, 3, 4), "-03:30"), [
            "09:00-09:30 Standup",
            "16:00-16:30 Bangalore sync",
            "20:00-20:30 Ops handover",
            "22:30-23:30 Release check",
            "23:00-23:45 Design review",
        ])
        self.assertEqual(agenda(self.ms, date(2024, 3, 5), "-03:30"), ["05:30-06:30 Planning"])

    def test_utc_and_ties(self):
        ms = self.ms + [parse_line("2024-03-05 10:00 +01:00 | 15 | Coffee")]
        self.assertEqual(agenda(ms, date(2024, 3, 4), "Z"), [
            "12:30-13:00 Standup",
            "19:30-20:00 Bangalore sync",
            "23:30-00:00 Ops handover",
        ])
        self.assertEqual(agenda(ms, date(2024, 3, 5), "Z")[-2:], ["09:00-09:15 Coffee", "09:00-10:00 Planning"])


class HiddenCli(unittest.TestCase):
    def run_cli(self, *argv):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(list(argv))
        return rc, buf.getvalue()

    def test_show(self):
        rc, out = self.run_cli("show", DATA, "--tz=-03:30")
        self.assertEqual(rc, 0)
        self.assertEqual(out.splitlines(), [
            "2024-03-04 09:00 -03:30  Standup",
            "2024-03-04 16:00 -03:30  Bangalore sync",
            "2024-03-04 20:00 -03:30  Ops handover",
            "2024-03-04 22:30 -03:30  Release check",
            "2024-03-04 23:00 -03:30  Design review",
            "2024-03-05 05:30 -03:30  Planning",
        ])

    def test_agenda(self):
        rc, out = self.run_cli("agenda", DATA, "--date", "2024-03-05", "--tz", "+0545")
        self.assertEqual(rc, 0)
        self.assertEqual(out.splitlines()[0], "01:15-01:45 Bangalore sync")
        self.assertEqual(len(out.splitlines()), 5)


if __name__ == "__main__":
    unittest.main()
