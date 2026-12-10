import argparse
import sys

from . import canonical, select


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pagesel", description="normalize a page-selection spec")
    ap.add_argument("spec")
    ap.add_argument("--total", type=int, default=None, help="number of pages in the document")
    a = ap.parse_args(argv)
    try:
        print(canonical(a.spec))
        if a.total is not None:
            print("pages: " + " ".join(str(p) for p in select(a.spec, a.total)))
    except ValueError as e:
        print("error: %s" % e, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
