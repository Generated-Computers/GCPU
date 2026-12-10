"""Command line: python -m tabular INPUT.csv [-f FORMAT] [-c COLS] [--plugin FILE]..."""
import argparse
import csv
import sys

from tabular.exporters import available_formats
from tabular.plugins import load_plugin
from tabular.run import export


def main(argv=None):
    p = argparse.ArgumentParser(prog="tabular", description="Convert a CSV file (with a header row) to another format.")
    p.add_argument("input", nargs="?", help="CSV file, '-' for stdin")
    p.add_argument("-f", "--format", default="csv", help="output format (default: csv)")
    p.add_argument("-c", "--columns", help="comma-separated columns to output (default: all, in file order)")
    p.add_argument("--plugin", action="append", default=[], metavar="FILE", help="load an exporter plugin file")
    p.add_argument("--list-formats", action="store_true", help="print the available formats and exit")
    args = p.parse_args(argv)
    for path in args.plugin:
        load_plugin(path)
    if args.list_formats:
        print("\n".join(available_formats()))
        return 0
    if args.input is None:
        p.error("the input file is required")
    f = sys.stdin if args.input == "-" else open(args.input, newline="", encoding="utf-8")
    try:
        reader = csv.DictReader(f)
        columns = args.columns.split(",") if args.columns else list(reader.fieldnames or [])
        rows = list(reader)
    finally:
        if f is not sys.stdin:
            f.close()
    try:
        export(rows, columns, args.format, sys.stdout)
    except ValueError as e:
        print("tabular: %s" % e, file=sys.stderr)
        return 2
    return 0
