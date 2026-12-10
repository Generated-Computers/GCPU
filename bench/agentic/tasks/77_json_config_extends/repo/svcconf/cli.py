"""python -m svcconf FILE [--get dotted.key]: print the effective configuration as JSON."""
import argparse
import json
import sys

from .errors import ConfigError
from .loader import load_config


def main(argv=None):
    ap = argparse.ArgumentParser(prog="svcconf", description="print the effective configuration")
    ap.add_argument("file", help="config file to load")
    ap.add_argument("--get", metavar="KEY", help="print only this dotted key, e.g. db.port")
    args = ap.parse_args(argv)
    try:
        cfg = load_config(args.file)
    except ConfigError as e:
        print("svcconf: %s" % e, file=sys.stderr)
        return 1
    value = cfg
    if args.get:
        for part in args.get.split("."):
            if not isinstance(value, dict) or part not in value:
                print("svcconf: no such key: %s" % args.get, file=sys.stderr)
                return 1
            value = value[part]
    print(json.dumps(value, indent=2, sort_keys=True))
    return 0
