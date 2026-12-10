import unittest

from cronlite import CronError, parse


class ParserTests(unittest.TestCase):
    def test_star_and_numbers(self):
        s = parse("30 9 * * *")
        self.assertEqual(s.minutes, [30])
        self.assertEqual(s.hours, [9])
        self.assertEqual(len(s.days), 31)
        self.assertEqual(len(s.weekdays), 7)

    def test_whitespace(self):
        self.assertEqual(parse("  0\t12  1 6  * ").hours, [12])

    def test_field_count(self):
        with self.assertRaises(CronError) as cm:
            parse("* * * *")
        self.assertEqual(str(cm.exception), "expected 5 fields, got 4")

    def test_out_of_range(self):
        cases = {"60 * * * *": "invalid minute field: '60'",
                 "* 24 * * *": "invalid hour field: '24'",
                 "* * 0 * *": "invalid day-of-month field: '0'",
                 "* * * 13 *": "invalid month field: '13'",
                 "* * * * x": "invalid day-of-week field: 'x'"}
        for expr, msg in cases.items():
            with self.assertRaises(CronError) as cm:
                parse(expr)
            self.assertEqual(str(cm.exception), msg)


if __name__ == "__main__":
    unittest.main()
