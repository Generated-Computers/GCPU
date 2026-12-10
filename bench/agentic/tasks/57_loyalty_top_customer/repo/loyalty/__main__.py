"""python3 -m loyalty points FILE... [--since YYYY-MM-DD] [--until YYYY-MM-DD] [--top N]"""
import argparse
import datetime
import sys

from .io import read_purchases
from .report import format_table, totals


def _date(s):
    return datetime.date.fromisoformat(s)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="loyalty")
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("points", help="points per customer")
    p.add_argument("files", nargs="+")
    p.add_argument("--since", type=_date, default=None, help="first day to count (inclusive)")
    p.add_argument("--until", type=_date, default=None, help="last day to count (inclusive)")
    p.add_argument("--top", type=int, default=None, help="only the N customers with the most points")
    a = ap.parse_args(argv)
    if a.cmd != "points":
        ap.print_help()
        return 2
    print(format_table(totals(read_purchases(a.files), a.since, a.until), a.top))
    return 0


if __name__ == "__main__":
    sys.exit(main())
