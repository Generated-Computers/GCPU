import argparse
import sys
from datetime import datetime

from .agenda import agenda
from .convert import to_offset
from .fmt import format_dt
from .offsets import parse_offset
from .parse import read_meetings


def main(argv=None):
    ap = argparse.ArgumentParser(prog="meetings")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("show", help="list all meetings in an offset")
    p.add_argument("file")
    p.add_argument("--tz", default="Z")
    p = sub.add_parser("agenda", help="one day's meetings in an offset")
    p.add_argument("file")
    p.add_argument("--date", required=True)
    p.add_argument("--tz", default="Z")
    a = ap.parse_args(argv)
    try:
        tz = parse_offset(a.tz)
        meetings = read_meetings(a.file)
        if a.cmd == "show":
            for m in sorted(meetings, key=lambda m: (m.start, m.title)):
                print("%s  %s" % (format_dt(to_offset(m.start, tz)), m.title))
        else:
            day = datetime.strptime(a.date, "%Y-%m-%d").date()
            for line in agenda(meetings, day, tz):
                print(line)
    except ValueError as e:
        print("error: %s" % e, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
