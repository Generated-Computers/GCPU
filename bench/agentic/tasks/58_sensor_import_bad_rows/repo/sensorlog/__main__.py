"""python3 -m sensorlog import FILE"""
import argparse
import sys

from .importer import import_csv
from .report import render


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sensorlog")
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("import", help="import a CSV export and print per-sensor statistics")
    p.add_argument("file")
    a = ap.parse_args(argv)
    if a.cmd != "import":
        ap.print_help()
        return 2
    readings, problems = import_csv(a.file)
    for lineno, reason in problems:
        print("line %d: %s" % (lineno, reason), file=sys.stderr)
    print(render(readings, len(problems)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
