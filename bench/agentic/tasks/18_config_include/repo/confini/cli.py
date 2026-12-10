"""python3 -m confini FILE [--get SECTION.KEY]"""
import argparse
import json
import sys

from .errors import ConfigError
from .loader import load


def main(argv=None):
    ap = argparse.ArgumentParser(prog="confini", description="Parse a config file and print it as JSON.")
    ap.add_argument("file")
    ap.add_argument("--get", metavar="SECTION.KEY", help="print a single value")
    args = ap.parse_args(argv)
    try:
        cfg = load(args.file)
    except ConfigError as e:
        print("confini: %s" % e, file=sys.stderr)
        return 1
    if args.get:
        section, _, key = args.get.rpartition(".")
        try:
            value = cfg[section][key]
        except KeyError:
            print("confini: no such key: %s" % args.get, file=sys.stderr)
            return 1
        print(json.dumps(value))
    else:
        print(json.dumps(cfg, indent=2, sort_keys=True))
    return 0
