"""Entry point of the devtool command line."""
import argparse

from . import __version__
from .commands import COMMANDS


def build_parser():
    """The complete argument parser: global options plus one subcommand per module in COMMANDS."""
    parser = argparse.ArgumentParser(prog="devtool", description="Build, serve and lint static sites.")
    parser.add_argument("--version", action="version", version="devtool " + __version__)
    parser.add_argument("-v", "--verbose", action="store_true", help="print more details")
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)
    for module in COMMANDS:
        module.register(subparsers)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args) or 0
