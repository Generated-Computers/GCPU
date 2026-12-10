"""Command line entry point: python3 -m bugbox [--db FILE] COMMAND ..."""
import argparse
import os
import sys

from . import storage
from .commands import COMMANDS
from .validation import ValidationError


def build_parser():
    ap = argparse.ArgumentParser(prog="bugbox", description="A tiny file-based issue tracker.")
    ap.add_argument("--db", default=os.environ.get("BUGBOX_DB", storage.DEFAULT_DB),
                    help="database file (default: $BUGBOX_DB or data/issues.jsonl)")
    sub = ap.add_subparsers(dest="command", metavar="COMMAND")
    sub.required = True
    for mod in COMMANDS:
        p = sub.add_parser(mod.NAME, help=mod.HELP, description=mod.HELP)
        mod.add_arguments(p)
        p.set_defaults(run=mod.run)
    return ap


def main(argv=None, out=None, err=None):
    """Run one command. Returns the exit status: 0 ok, 1 not found / bad database, 2 invalid input."""
    out = out or sys.stdout
    err = err or sys.stderr
    args = build_parser().parse_args(argv)
    try:
        return args.run(args, out) or 0
    except ValidationError as e:
        print("error: %s" % e, file=err)
        return 2
    except (storage.NotFound, storage.StorageError) as e:
        print("error: %s" % e, file=err)
        return 1
