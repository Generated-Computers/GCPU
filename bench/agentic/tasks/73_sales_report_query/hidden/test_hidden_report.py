import os
import subprocess
import sys
import tempfile
import unittest

from salesrep import db, report

CUSTOMERS = [
    (1, "Atlas Freight", "north"),
    (2, "Baker Supplies", "south"),
    (3, "Crane Logistics", "north"),
    (4, "Delta Foods", "east"),
    (5, "Ember Labs", "west"),
    (6, "Fjord Media", "east"),
    (7, "Granite Works", "south"),
    (8, "Harbor Tools", "north"),
]
ORDERS = [
    # (customer_id, placed_at, amount_cents, status)
    (1, "2025-12-01T00:00:00", 250, "paid"),
    (4, "2025-12-31T23:59:59", 400, "paid"),
    (7, "2025-12-24T09:00:00", 1200, "paid"),
    (1, "2026-01-01T00:00:00", 1000, "paid"),
    (1, "2026-01-31T12:00:00", 1500, "shipped"),
    (2, "2026-01-31T23:59:59", 2500, "paid"),
    (3, "2026-01-31T00:00:00", 700, "paid"),
    (6, "2026-02-01T00:00:00", 900, "paid"),
    (7, "2026-01-15T10:00:00", 5000, "cancelled"),
    (8, "2026-01-10T10:00:00", 1000, "paid"),
    (8, "2026-01-20T10:00:00", 1500, "shipped"),
    (4, "2026-02-28T23:59:59", 3000, "paid"),
    (3, "2026-03-01T00:00:00", 800, "paid"),
    (2, "2026-02-10T08:00:00", 4400, "cancelled"),
    (8, "2026-04-30T23:59:59", 4200, "paid"),
    (6, "2026-04-01T00:00:00", 300, "paid"),
    (2, "2026-05-01T00:00:00", 999, "paid"),
    (3, "2028-02-29T23:59:59", 1234, "paid"),
    (1, "2028-03-01T00:00:00", 1, "paid"),
    (6, "2026-03-31T23:59:59", 650, "shipped"),
    (6, "2026-03-31T23:59:59", 50, "cancelled"),
]
MONTHS = [(2025, 12), (2026, 1), (2026, 2), (2026, 3), (2026, 4), (2026, 5), (2026, 7), (2028, 2)]


def make_db(path=":memory:"):
    conn = db.connect(path)
    conn.executemany("INSERT INTO customers (id, name, region) VALUES (?, ?, ?)", CUSTOMERS)
    conn.executemany("INSERT INTO orders (customer_id, placed_at, amount_cents, status) VALUES (?, ?, ?, ?)",
                     ORDERS)
    conn.commit()
    return conn


def expected_customers(year, month):
    prefix = "%04d-%02d-" % (year, month)
    rows = []
    for cid, name, region in CUSTOMERS:
        mine = [o for o in ORDERS if o[0] == cid and o[3] != "cancelled" and o[1].startswith(prefix)]
        rows.append((name, region, len(mine), sum(o[2] for o in mine)))
    rows.sort(key=lambda r: (-r[3], r[0]))
    return rows


def expected_regions(year, month):
    agg = {}
    for name, region, count, total in expected_customers(year, month):
        c, t = agg.get(region, (0, 0))
        agg[region] = (c + count, t + total)
    return [(r, agg[r][0], agg[r][1]) for r in sorted(agg)]


JANUARY_CLI = """\
Sales report 2026-01
customer             region   orders      total
Atlas Freight        north         2      25.00
Baker Supplies       south         1      25.00
Harbor Tools         north         2      25.00
Crane Logistics      north         1       7.00
Delta Foods          east          0       0.00
Ember Labs           west          0       0.00
Fjord Media          east          0       0.00
Granite Works        south         0       0.00
TOTAL                              6      82.00
"""

JANUARY_REGIONS_CLI = """\
Sales report 2026-01
region       orders      total
east              0       0.00
north             5      57.00
south             1      25.00
west              0       0.00
TOTAL             6      82.00
"""


class HiddenReportTest(unittest.TestCase):
    def setUp(self):
        self.conn = make_db()

    def tearDown(self):
        self.conn.close()

    def test_monthly_report_all_months(self):
        for year, month in MONTHS:
            with self.subTest(month="%04d-%02d" % (year, month)):
                got = [tuple(r) for r in report.monthly_report(self.conn, year, month)]
                self.assertEqual(got, expected_customers(year, month))

    def test_region_totals_all_months(self):
        for year, month in MONTHS:
            with self.subTest(month="%04d-%02d" % (year, month)):
                got = [tuple(r) for r in report.region_totals(self.conn, year, month)]
                self.assertEqual(got, expected_regions(year, month))

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "shop.db")
            make_db(path).close()
            for extra, want in (([], JANUARY_CLI), (["--regions"], JANUARY_REGIONS_CLI)):
                p = subprocess.run([sys.executable, "-m", "salesrep", path, "2026-01"] + extra,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
                self.assertEqual(p.returncode, 0, p.stderr)
                self.assertEqual(p.stdout, want)


if __name__ == "__main__":
    unittest.main()
