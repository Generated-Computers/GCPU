"""python3 -m textdiff COMMAND ..."""
import argparse
import sys

from .diff import unified_diff
from .errors import PatchError
from .stat import diffstat, format_stat


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return f.read()


def write(path, text):
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def cmd_diff(args):
    patch = unified_diff(read(args.old), read(args.new), args.old, args.new, args.context)
    sys.stdout.write(patch)
    return 1 if patch else 0


def cmd_stat(args):
    print(format_stat(diffstat(read(args.patch))))
    return 0


def build_parser():
    ap = argparse.ArgumentParser(prog="textdiff")
    sub = ap.add_subparsers(dest="cmd")
    sub.required = True
    p = sub.add_parser("diff", help="print a unified diff (exit 1 if the files differ)")
    p.add_argument("old")
    p.add_argument("new")
    p.add_argument("-U", "--context", type=int, default=3)
    p.set_defaults(func=cmd_diff)
    p = sub.add_parser("stat", help="summarize a patch")
    p.add_argument("patch")
    p.set_defaults(func=cmd_stat)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (PatchError, OSError) as e:
        print("error: %s" % e, file=sys.stderr)
        return 2
