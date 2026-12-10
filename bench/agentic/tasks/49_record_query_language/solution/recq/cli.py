"""python3 -m recq FILE [options]"""
import argparse
import sys

from .filters import eq_filter, parse_eq
from .query import compile_query
from .output import format_jsonl, format_table
from .records import load_jsonl
from .sorting import sort_records


def build_parser():
    ap = argparse.ArgumentParser(prog="recq", description="query JSON-lines records")
    ap.add_argument("file")
    ap.add_argument("--eq", action="append", default=[], metavar="FIELD=VALUE")
    ap.add_argument("--where", default=None, metavar="EXPR", help="filter with a query (see README)")
    ap.add_argument("--sort", default=None, metavar="FIELD")
    ap.add_argument("--desc", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--fields", default=None, help="comma-separated output fields")
    ap.add_argument("--format", choices=["jsonl", "table"], default="jsonl")
    return ap


def run(a):
    records = load_jsonl(a.file)
    if a.eq:
        pred = eq_filter([parse_eq(x) for x in a.eq])
        records = [r for r in records if pred(r)]
    if a.where is not None:
        where = compile_query(a.where)
        records = [r for r in records if where(r)]
    if a.sort:
        records = sort_records(records, a.sort, a.desc)
    if a.limit is not None:
        records = records[:a.limit]
    fields = a.fields.split(",") if a.fields else None
    if a.format == "table":
        if not fields:
            raise ValueError("--format table needs --fields")
        return format_table(records, fields)
    return format_jsonl(records, fields)


def main(argv=None):
    a = build_parser().parse_args(argv)
    try:
        sys.stdout.write(run(a))
    except ValueError as e:
        print("error: %s" % e, file=sys.stderr)
        return 2
    except OSError as e:
        print("error: %s" % e, file=sys.stderr)
        return 1
    return 0
