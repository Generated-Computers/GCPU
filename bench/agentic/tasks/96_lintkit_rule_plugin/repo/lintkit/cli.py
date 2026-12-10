"""python3 -m lintkit [--list-rules] [--select CODES] FILE...

Prints one `path:line:col: CODE message` line per finding; exit status 1 if there were findings, 0 if not,
2 on usage errors (including unknown codes in --select)."""
import argparse
import sys

from .core import format_finding, lint_file
from .registry import all_rules


def main(argv=None, out=None):
    out = out or sys.stdout
    p = argparse.ArgumentParser(prog="lintkit", description="Line-based linter for text files.")
    p.add_argument("--list-rules", action="store_true", help="print `CODE name: summary` for every rule")
    p.add_argument("--select", metavar="CODES", help="comma-separated rule codes to run (default: all)")
    p.add_argument("files", nargs="*", metavar="FILE")
    args = p.parse_args(argv)
    if args.list_rules:
        for cls in all_rules():
            out.write("%s %s: %s\n" % (cls.code, cls.name, cls.summary))
        return 0
    if not args.files:
        p.error("no files given")
    select = None
    if args.select:
        select = [c.strip().upper() for c in args.select.split(",") if c.strip()]
    count = 0
    for path in args.files:
        try:
            findings = lint_file(path, select)
        except ValueError as e:
            p.error(str(e))
        for f in findings:
            out.write(format_finding(f) + "\n")
            count += 1
    return 1 if count else 0
