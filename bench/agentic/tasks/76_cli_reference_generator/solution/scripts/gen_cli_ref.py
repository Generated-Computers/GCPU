#!/usr/bin/env python3
"""Regenerate the command reference in README.md from devtool's argparse definitions.

    python3 scripts/gen_cli_ref.py           # rewrite the section between the markers
    python3 scripts/gen_cli_ref.py --check   # exit 1 if README.md is out of date (writes nothing)
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from devtool.cli import build_parser  # noqa: E402

README = os.path.join(ROOT, "README.md")
BEGIN = "<!-- BEGIN CLI REFERENCE -->"
END = "<!-- END CLI REFERENCE -->"


def _subcommands(parser):
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return action.choices
    raise SystemExit("gen_cli_ref: the parser has no subcommands")


def _invocation(action):
    if not action.option_strings:
        return action.metavar or action.dest.upper()
    text = ", ".join(action.option_strings)
    if action.nargs != 0:
        if action.choices is not None:
            value = "{%s}" % ",".join(str(c) for c in action.choices)
        else:
            value = action.metavar or action.dest.upper()
        text += " " + value
    return text


def _description(action):
    text = action.help or ""
    if action.nargs != 0 and action.default is not None:
        text += " (default: `%s`)" % (action.default,)
    return text


def reference(parser):
    """The generated markdown (without the marker lines)."""
    blocks = []
    for name, sub in _subcommands(parser).items():
        lines = ["### `devtool %s`" % name, "", sub.description or "", "",
                 "| argument | description |", "| --- | --- |"]
        for action in sub._actions:
            if isinstance(action, argparse._HelpAction):
                continue
            lines.append("| `%s` | %s |" % (_invocation(action), _description(action)))
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def render(readme):
    """README text with the section between the markers replaced by the generated reference."""
    start = readme.index(BEGIN) + len(BEGIN)
    end = readme.index(END, start)
    return readme[:start] + "\n" + reference(build_parser()) + "\n" + readme[end:]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Regenerate the CLI reference in README.md.")
    ap.add_argument("--check", action="store_true", help="don't write; exit 1 if README.md is out of date")
    args = ap.parse_args(argv)
    with open(README, encoding="utf-8") as f:
        old = f.read()
    new = render(old)
    if args.check:
        if new != old:
            print("README.md CLI reference is out of date")
            return 1
        return 0
    if new != old:
        with open(README, "w", encoding="utf-8") as f:
            f.write(new)
    return 0


if __name__ == "__main__":
    sys.exit(main())
