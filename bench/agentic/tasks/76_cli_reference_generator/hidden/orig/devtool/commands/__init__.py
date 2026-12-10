"""Subcommands. Each module has register(subparsers), which adds its parser and sets func=run."""
from . import build, clean, init, lint, serve

# order in which the subcommands appear in `devtool --help` (and in the docs)
COMMANDS = [init, build, serve, lint, clean]
