"""Command line: python3 -m invoicer FILE [--format text|md|csv] [-o OUT]."""
import argparse
import sys

from .errors import InvoiceError
from .parser import parse_text
from .render import RENDERERS, render
from .totals import compute_totals


def main(argv=None):
    ap = argparse.ArgumentParser(prog="invoicer", description="Render a plain-text invoice.")
    ap.add_argument("file", help="invoice file (docs/format.md)")
    ap.add_argument("-f", "--format", default="text", choices=sorted(RENDERERS))
    ap.add_argument("-o", "--output", help="write here instead of stdout")
    args = ap.parse_args(argv)
    try:
        with open(args.file, encoding="utf-8") as fh:
            invoice = parse_text(fh.read())
    except OSError as e:
        print("invoicer: error: %s" % e, file=sys.stderr)
        return 1
    except InvoiceError as e:
        print("invoicer: error: %s: %s" % (args.file, e), file=sys.stderr)
        return 1
    out = render(invoice, compute_totals(invoice), args.format)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(out)
    else:
        sys.stdout.write(out)
    return 0
