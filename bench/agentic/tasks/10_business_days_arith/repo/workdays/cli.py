"""Command line interface: add / between."""
import argparse
import datetime
import io
import sys

from .busdays import BusinessCalendar
from .holidays import parse_holidays


def _date(text):
    try:
        return datetime.datetime.strptime(text, "%Y-%m-%d").date()
    except ValueError:
        raise argparse.ArgumentTypeError("not a YYYY-MM-DD date: %r" % text)


def _calendar(args):
    holidays = {}
    if args.holidays:
        with io.open(args.holidays, encoding="utf-8") as fh:
            holidays = parse_holidays(fh.read(), observed=args.observed)
    return BusinessCalendar(holidays)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="workdays")
    sub = ap.add_subparsers(dest="cmd")
    p_add = sub.add_parser("add", help="add N business days to DATE")
    p_add.add_argument("date", type=_date)
    p_add.add_argument("n", type=int)
    p_btw = sub.add_parser("between", help="business days in [START, END)")
    p_btw.add_argument("start", type=_date)
    p_btw.add_argument("end", type=_date)
    for p in (p_add, p_btw):
        p.add_argument("--holidays", metavar="FILE")
        p.add_argument("--observed", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd is None:
        ap.print_help()
        return 2
    cal = _calendar(args)
    if args.cmd == "add":
        print(cal.add_business_days(args.date, args.n).isoformat())
    else:
        print(cal.business_days_between(args.start, args.end))
    return 0
