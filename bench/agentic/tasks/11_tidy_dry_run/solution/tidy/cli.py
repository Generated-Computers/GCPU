"""Command line entry point: python3 -m tidy [ROOT] [-p PATTERN ...] [-d DIRNAME ...] [-q] [-n]"""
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
    ap.add_argument("-n", "--dry-run", action="store_true", help="show what would be removed, delete nothing")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if not os.path.isdir(args.root):
        print("tidy: not a directory: %s" % args.root, file=sys.stderr)
        return 2
    patterns = args.pattern or DEFAULT_PATTERNS
    dirs = args.dirs or DEFAULT_DIRS
    junk = find_junk(args.root, patterns, dirs)
    if args.dry_run:
        if not args.quiet:
            for rel in junk:
                print("would remove " + rel)
        print("%d item(s) would be removed" % len(junk))
        return 0
    n = remove_paths(args.root, junk)
    if not args.quiet:
        for rel in junk:
            print("removed " + rel)
    print("%d item(s) removed" % n)
    return 0
