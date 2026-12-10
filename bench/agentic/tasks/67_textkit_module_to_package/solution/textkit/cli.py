"""textkit command line: python3 -m textkit <command> ..."""
import argparse
import csv
import sys

from textkit.formatting.durations import format_duration, parse_duration
from textkit.formatting.numbers import human_bytes
from textkit.formatting.tables import format_table
from textkit.slugify import slugify
from textkit.wrap import wrap_text


def build_parser():
    p = argparse.ArgumentParser(prog="textkit", description="small text utilities")
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("table", help="render a CSV file as a table")
    t.add_argument("csv_file")
    t.add_argument("--no-header", action="store_true", help="the first row is data, not a header")
    b = sub.add_parser("bytes", help="format byte counts")
    b.add_argument("counts", nargs="+", type=int)
    b.add_argument("--binary", action="store_true", help="1024-based units")
    d = sub.add_parser("duration", help="normalise durations like '90m'")
    d.add_argument("durations", nargs="+")
    s = sub.add_parser("slug", help="make a URL slug")
    s.add_argument("text")
    w = sub.add_parser("wrap", help="wrap standard input")
    w.add_argument("--width", type=int, default=72)
    return p


def _number(text):
    for conv in (int, float):
        try:
            return conv(text)
        except ValueError:
            pass
    return text


def main(argv=None, out=None):
    out = out or sys.stdout
    args = build_parser().parse_args(argv)
    if args.command == "table":
        with open(args.csv_file, newline="") as f:
            rows = list(csv.reader(f))
        headers = None if args.no_header or not rows else rows.pop(0)
        print(format_table([[_number(c) for c in r] for r in rows], headers=headers), file=out)
    elif args.command == "bytes":
        for n in args.counts:
            print(human_bytes(n, binary=args.binary), file=out)
    elif args.command == "duration":
        for text in args.durations:
            try:
                print(format_duration(parse_duration(text)), file=out)
            except ValueError as e:
                print("error: %s" % e, file=sys.stderr)
                return 1
    elif args.command == "slug":
        print(slugify(args.text), file=out)
    elif args.command == "wrap":
        for line in wrap_text(sys.stdin.read(), args.width):
            print(line, file=out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
