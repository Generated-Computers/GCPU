import unittest
from datetime import date

from meetings import agenda, format_dt, parse_line


class AgendaTests(unittest.TestCase):
    def test_parse_line(self):
        m = parse_line("2024-03-04 09:00 +01:00 | 30 | Standup")
        self.assertEqual(m.title, "Standup")
        self.assertEqual(format_dt(m.start), "2024-03-04 09:00 +01:00")
        self.assertEqual(format_dt(m.end), "2024-03-04 09:30 +01:00")

    def test_agenda_same_offset(self):
        ms = [parse_line("2024-03-04 14:00 +01:00 | 60 | Planning"),
              parse_line("2024-03-04 09:00 +01:00 | 15 | Standup"),
              parse_line("2024-03-05 09:00 +01:00 | 15 | Standup")]
        self.assertEqual(agenda(ms, date(2024, 3, 4), "+01:00"),
                         ["09:00-09:15 Standup", "14:00-15:00 Planning"])


if __name__ == "__main__":
    unittest.main()
