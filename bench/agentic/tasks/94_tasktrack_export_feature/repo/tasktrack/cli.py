"""Command-line entry point: python3 -m tasktrack [--store FILE] COMMAND [options]"""
import argparse
import sys

from . import __version__
from .commands import COMMANDS
from .store import Store, resolve_path


def build_parser():
    p = argparse.ArgumentParser(prog="tasktrack", description="Keep track of small tasks in a JSON file.")
    p.add_argument("--store", metavar="FILE", help="task file (default: $TASKTRACK_STORE or ./tasktrack.json)")
    p.add_argument("--version", action="version", version="tasktrack " + __version__)
    sub = p.add_subparsers(dest="command", metavar="COMMAND")
    sub.required = True
    for name, mod in COMMANDS.items():
        mod.configure(sub.add_parser(name, help=mod.HELP, description=mod.__doc__))
    return p


def main(argv=None, out=None):
    args = build_parser().parse_args(argv)
    store = Store(resolve_path(args.store))
    return COMMANDS[args.command].run(args, store, out or sys.stdout)
