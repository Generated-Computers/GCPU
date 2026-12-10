"""python3 -m salesrep FILE [--by region|product] [--format text|csv|markdown] [--top N]"""
import argparse
import sys

from .data import load_sales
from .formatters import FORMATTERS
from .summary import summarize


def build_parser():
    ap = argparse.ArgumentParser(prog="salesrep", description="Summarise a sales CSV.")
    ap.add_argument("file")
    ap.add_argument("--by", choices=["region", "product"], default="region")
    ap.add_argument("--format", choices=sorted(FORMATTERS), default="text")
    ap.add_argument("--top", type=int, default=None, metavar="N")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        rows = load_sales(args.file)
    except (OSError, ValueError) as e:
        print("salesrep: %s" % e, file=sys.stderr)
        return 1
    summary = summarize(rows, args.by)
    if args.top is not None:
        summary = summary[:args.top]
    sys.stdout.write(FORMATTERS[args.format](summary, args.by))
    return 0
