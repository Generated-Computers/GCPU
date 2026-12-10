"""Command line: python3 -m pagerkit --data FILE <command> ...

The CLI talks to a FakeTransport loaded from a JSON file (resource -> list of records).
"""
import argparse
import json
import sys

from .client import Client
from .errors import ApiError
from .export import export_csv
from .stats import top_values
from .transport import FakeTransport


def _filters(pairs):
    out = {}
    for pair in pairs or []:
        key, sep, value = pair.partition("=")
        if not sep:
            raise SystemExit("bad --filter %r (expected key=value)" % pair)
        try:
            out[key] = json.loads(value)
        except ValueError:
            out[key] = value
    return out


def build_parser():
    p = argparse.ArgumentParser(prog="pagerkit")
    p.add_argument("--data", required=True, help="JSON file with the records to serve")
    sub = p.add_subparsers(dest="command", required=True)
    ls = sub.add_parser("list", help="print every record as one JSON object per line")
    ls.add_argument("resource")
    ls.add_argument("--batch-size", type=int, default=50, help="records per API call (default 50)")
    ls.add_argument("--filter", action="append", metavar="KEY=VALUE", help="only records with this value")
    ex = sub.add_parser("export", help="export records as CSV")
    ex.add_argument("resource")
    ex.add_argument("--fields", required=True, help="comma-separated field names")
    ex.add_argument("--batch-size", type=int, default=50, help="records per API call (default 50)")
    top = sub.add_parser("top", help="most common values of a field")
    top.add_argument("resource")
    top.add_argument("field")
    top.add_argument("-n", type=int, default=3)
    return p


def main(argv=None, out=None):
    out = out or sys.stdout
    args = build_parser().parse_args(argv)
    client = Client(FakeTransport.from_json_file(args.data))
    try:
        if args.command == "list":
            records = client.list_items(args.resource, batch_size=args.batch_size, filters=_filters(args.filter))
            for record in records:
                print(json.dumps(record, sort_keys=True), file=out)
        elif args.command == "export":
            export_csv(client, args.resource, args.fields.split(","), out, batch_size=args.batch_size)
        elif args.command == "top":
            for value, count in top_values(client, args.resource, args.field, args.n):
                print("%s\t%d" % (value, count), file=out)
    except (ApiError, ValueError) as e:
        print("pagerkit: %s" % e, file=sys.stderr)
        return 1
    return 0
