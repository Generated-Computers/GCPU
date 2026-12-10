"""python3 -m roomcheck BOOKINGS.csv"""
import argparse
import sys

from .conflicts import find_conflicts
from .loader import LoadError, load_bookings
from .report import format_report


def main(argv=None):
    ap = argparse.ArgumentParser(prog="roomcheck", description="find double-booked meeting rooms")
    ap.add_argument("csv", help="booking export (id,room,start,end)")
    args = ap.parse_args(argv)
    try:
        bookings = load_bookings(args.csv)
    except (LoadError, OSError) as e:
        print("error: %s" % e, file=sys.stderr)
        return 1
    conflicts = find_conflicts(bookings)
    sys.stdout.write(format_report(bookings, conflicts))
    return 2 if conflicts else 0
