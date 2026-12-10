import argparse
import sys

from .loader import load_invoice
from .render import render


def main(argv=None):
    ap = argparse.ArgumentParser(prog="billing")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("invoice", help="render an invoice file")
    p.add_argument("file")
    a = ap.parse_args(argv)
    print(render(load_invoice(a.file)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
