"""python3 -m cronlite next EXPR [--after 'YYYY-MM-DD HH:MM'] [-n N]"""
import argparse
import sys
from datetime import datetime

from .errors import CronError
from .fields import WEEKDAY_ABBR, cron_weekday
from .parser import parse


def format_time(dt):
    """'2025-01-06 09:00 Mon'"""
    return "%s %s" % (dt.strftime("%Y-%m-%d %H:%M"), WEEKDAY_ABBR[cron_weekday(dt.date())])


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cronlite")
    sub = ap.add_subparsers(dest="cmd")
    sub.required = True
    p = sub.add_parser("next", help="print the next run times of a cron expression")
    p.add_argument("expr", help="cron expression, quoted: '*/5 9-17 * * mon-fri'")
    p.add_argument("--after", default=None, help="start time 'YYYY-MM-DD HH:MM' (default: now)")
    p.add_argument("-n", type=int, default=5, help="number of run times (default 5)")
    args = ap.parse_args(argv)
    try:
        after = datetime.strptime(args.after, "%Y-%m-%d %H:%M") if args.after else datetime.now()
    except ValueError:
        print("error: --after must look like 'YYYY-MM-DD HH:MM'", file=sys.stderr)
        return 2
    try:
        for t in parse(args.expr).next_runs(after, args.n):
            print(format_time(t))
    except CronError as e:
        print("error: %s" % e, file=sys.stderr)
        return 2
    return 0
