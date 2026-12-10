"""Usage: python3 -m invent.cli STOCK.json [--search TEXT] [--threshold N]

STOCK.json is a list of item records ({"sku", "name", "price", "qty", "tags", "category"})."""
import argparse
import json
import sys

from invent.models import Inventory
from invent.queries import low_stock, search


def main(argv=None):
    ap = argparse.ArgumentParser(prog="invent")
    ap.add_argument("stock")
    ap.add_argument("--search")
    ap.add_argument("--threshold", type=int, default=5)
    args = ap.parse_args(argv)
    with open(args.stock) as f:
        inv = Inventory.from_records(json.load(f))
    if args.search:
        for item in search(inv, args.search):
            print("%s  %s" % (item.sku, item.name))
        return 0
    print(inv.report(args.threshold))
    for item in low_stock(inv, args.threshold):
        print("reorder %s (%d left)" % (item.sku, item.qty))
    return 0


if __name__ == "__main__":
    sys.exit(main())
