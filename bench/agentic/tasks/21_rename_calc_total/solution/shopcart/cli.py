"""Usage: python3 -m shopcart.cli REGION NAME:PRICE_CENTS:QTY [...]

Prints the total in cents."""
import sys

from shopcart.pricing import compute_total


def parse_item(spec):
    name, price, qty = spec.rsplit(":", 2)
    return name, int(price), int(qty)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 2:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    region, specs = argv[0], argv[1:]
    items = [parse_item(s) for s in specs]
    print(compute_total(items, region))
    return 0


if __name__ == "__main__":
    sys.exit(main())
