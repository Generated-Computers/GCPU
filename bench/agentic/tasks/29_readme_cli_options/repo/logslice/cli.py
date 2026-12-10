"""Command line entry point: python3 -m logslice.cli --help"""
import argparse
import re
import sys

from . import __version__
from .output import render
from .parse import LEVELS, parse_line, parse_time


def build_parser():
    p = argparse.ArgumentParser(prog="logslice", description="Slice and filter log files by time, level and text.")
    p.add_argument("files", nargs="+", metavar="FILE", help="log files to read ('-' for stdin)")
    p.add_argument("--since", metavar="TIME", help="only lines at or after TIME (ISO 8601)")
    p.add_argument("--until", metavar="TIME", help="only lines before TIME (ISO 8601)")
    p.add_argument("-l", "--level", choices=LEVELS, default="info", help="minimum level to show")
    p.add_argument("--grep", "-g", metavar="REGEX", action="append", help="only lines matching REGEX (repeatable)")
    p.add_argument("-v", "--invert-match", action="store_true", help="show the lines that do NOT match --grep")
    p.add_argument("-n", "--max-lines", type=int, default=1000, metavar="N", help="stop after N lines")
    p.add_argument("-C", "--context", type=int, default=0, metavar="N", help="also show N lines around each match")
    p.add_argument("--format", choices=["text", "json", "csv"], default="text", help="output format")
    p.add_argument("--tz", choices=["UTC", "CET", "EST"], default="UTC", help="time zone for --since/--until")
    p.add_argument("--no-color", dest="color", action="store_false", help="disable ANSI colors")
    p.add_argument("-q", "--quiet", action="count", help="suppress the summary line (stderr)")
    p.add_argument("--version", action="version", version="%(prog)s " + __version__)
    return p


def select(records, args):
    since = parse_time(args.since, args.tz) if args.since else None
    until = parse_time(args.until, args.tz) if args.until else None
    patterns = [re.compile(g) for g in (args.grep or [])]
    min_level = LEVELS.index(args.level)
    hits = []
    for i, r in enumerate(records):
        if LEVELS.index(r.level) < min_level:
            continue
        if (since and r.time < since) or (until and r.time >= until):
            continue
        if patterns:
            matched = any(p.search(r.message) for p in patterns)
            if matched == args.invert_match:
                continue
        hits.append(i)
    keep = set()
    for i in hits:
        keep.update(range(max(0, i - args.context), min(len(records), i + args.context + 1)))
    return [records[i] for i in sorted(keep)][: args.max_lines]


def read_records(files):
    records = []
    for name in files:
        f = sys.stdin if name == "-" else open(name)
        try:
            records.extend(r for r in map(parse_line, f) if r is not None)
        finally:
            if f is not sys.stdin:
                f.close()
    return records


def main(argv=None):
    args = build_parser().parse_args(argv)
    records = read_records(args.files)
    chosen = select(records, args)
    color = args.color and args.format == "text" and sys.stdout.isatty()
    text = render(chosen, args.format, color)
    if text:
        print(text)
    if not args.quiet:
        print("%d of %d lines" % (len(chosen), len(records)), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
