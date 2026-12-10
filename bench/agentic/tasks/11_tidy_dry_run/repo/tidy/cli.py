"""Command line entry point: python3 -m tidy [ROOT] [-p PATTERN ...] [-d DIRNAME ...] [-q]"""
import argparse
import os
import sys

from .core import DEFAULT_DIRS, DEFAULT_PATTERNS, find_junk, remove_paths


def build_parser():
    ap = argparse.ArgumentParser(prog="tidy", description="Remove build and editor junk below a directory.")
    ap.add_argument("root", nargs="?", default=".", help="directory to clean (default: .)")
    ap.add_argument("-p", "--pattern", action="append", default=None,
                    help="file glob to remove (repeatable; replaces the defaults)")
    ap.add_argument("-d", "--dir", action="append", default=None, dest="dirs",
                    help="directory name to remove (repeatable; replaces the defaults)")
    ap.add_argument("-q", "--quiet", action="store_true", help="only print the summary line")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if not os.path.isdir(args.root):
        print("tidy: not a directory: %s" % args.root, file=sys.stderr)
        return 2
    patterns = args.pattern or DEFAULT_PATTERNS
    dirs = args.dirs or DEFAULT_DIRS
    junk = find_junk(args.root, patterns, dirs)
    n = remove_paths(args.root, junk)
    if not args.quiet:
        for rel in junk:
            print("removed " + rel)
    print("%d item(s) removed" % n)
    return 0
