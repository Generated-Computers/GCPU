"""python3 -m textpipe [-t SPEC ...] [FILE] | --list"""
import argparse
import sys

from .registry import TransformError, names, run


def build_parser():
    ap = argparse.ArgumentParser(prog="textpipe", description="Apply a chain of text transforms.")
    ap.add_argument("file", nargs="?", help="input file (default: stdin)")
    ap.add_argument("-t", "--transform", action="append", default=[], metavar="SPEC",
                    help="transform spec NAME[:ARG...] (repeatable, applied in order)")
    ap.add_argument("--list", action="store_true", help="list the available transforms")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.list:
        for n in names():
            print(n)
        return 0
    if args.file:
        with open(args.file, newline="") as f:
            text = f.read()
    else:
        text = sys.stdin.read()
    try:
        out = run(text, args.transform)
    except TransformError as e:
        print("textpipe: %s" % e, file=sys.stderr)
        return 2
    sys.stdout.write(out)
    return 0
