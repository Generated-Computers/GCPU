"""python3 -m calc [-D NAME=VALUE ...] EXPRESSION"""
import argparse
import sys

from . import CalcError, evaluate


def _number(text):
    try:
        return int(text)
    except ValueError:
        return float(text)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="calc", description="Evaluate an arithmetic expression.")
    ap.add_argument("-D", dest="defs", action="append", default=[], metavar="NAME=VALUE")
    ap.add_argument("expression")
    args = ap.parse_args(argv)
    variables = {}
    for d in args.defs:
        name, _, value = d.partition("=")
        variables[name.strip()] = _number(value.strip())
    try:
        print(evaluate(args.expression, variables))
    except CalcError as e:
        sys.stderr.write("error: %s\n" % e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
