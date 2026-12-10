"""Command line interface: python3 -m salesrep DB YYYY-MM [--regions]"""
import argparse

from . import db, report


def money(cents):
    """Format an amount in cents as '1234.50'."""
    return "%d.%02d" % divmod(cents, 100)


def parse_month(text):
    """'2026-01' -> (2026, 1); raises ValueError for anything else."""
    year, month = text.split("-")
    year, month = int(year), int(month)
    if len(text) != 7 or not 1 <= month <= 12:
        raise ValueError(text)
    return year, month


def main(argv=None):
    ap = argparse.ArgumentParser(prog="salesrep", description="Monthly sales report.")
    ap.add_argument("db", help="path to the SQLite database")
    ap.add_argument("month", help="month as YYYY-MM")
    ap.add_argument("--regions", action="store_true", help="totals per region instead of per customer")
    args = ap.parse_args(argv)
    try:
        year, month = parse_month(args.month)
    except ValueError:
        ap.error("month must look like 2026-01, got %r" % args.month)

    conn = db.connect(args.db)
    print("Sales report %04d-%02d" % (year, month))
    if args.regions:
        rows = report.region_totals(conn, year, month)
        print("%-12s %6s %10s" % ("region", "orders", "total"))
        for region, count, total in rows:
            print("%-12s %6d %10s" % (region, count, money(total)))
        print("%-12s %6d %10s" % ("TOTAL", sum(r[1] for r in rows), money(sum(r[2] for r in rows))))
    else:
        rows = report.monthly_report(conn, year, month)
        print("%-20s %-8s %6s %10s" % ("customer", "region", "orders", "total"))
        for name, region, count, total in rows:
            print("%-20s %-8s %6d %10s" % (name, region, count, money(total)))
        print("%-29s %6d %10s" % ("TOTAL", sum(r[2] for r in rows), money(sum(r[3] for r in rows))))
    conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
