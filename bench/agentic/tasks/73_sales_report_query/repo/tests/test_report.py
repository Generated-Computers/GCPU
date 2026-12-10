import os
import unittest

from salesrep import db, report

FIXTURE = os.path.join(os.path.dirname(__file__), "..", "fixtures", "sample.sql")


class ReportTest(unittest.TestCase):
    def setUp(self):
        self.conn = db.connect()
        db.load_sql(self.conn, FIXTURE)

    def tearDown(self):
        self.conn.close()

    def test_january(self):
        self.assertEqual(report.monthly_report(self.conn, 2026, 1), [
            ("Acme Corp", "north", 2, 16550),
            ("Birch & Co", "south", 2, 12000),
            ("Dune Traders", "east", 1, 2500),
            ("Cobalt Ltd", "north", 0, 0),
            ("Elm Studio", "south", 0, 0),
        ])

    def test_february(self):
        self.assertEqual(report.monthly_report(self.conn, 2026, 2), [
            ("Dune Traders", "east", 1, 9900),
            ("Elm Studio", "south", 1, 1500),
            ("Acme Corp", "north", 0, 0),
            ("Birch & Co", "south", 0, 0),
            ("Cobalt Ltd", "north", 0, 0),
        ])

    def test_region_totals_january(self):
        self.assertEqual(report.region_totals(self.conn, 2026, 1), [
            ("east", 1, 2500),
            ("north", 2, 16550),
            ("south", 2, 12000),
        ])


if __name__ == "__main__":
    unittest.main()
