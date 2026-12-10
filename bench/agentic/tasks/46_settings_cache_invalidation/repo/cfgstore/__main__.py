import argparse
import json
import sys

from .loader import dump_json, load_json


def _parse_value(text):
    try:
        return json.loads(text)
    except ValueError:
        return text


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cfgstore")
    ap.add_argument("file")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("get")
    g.add_argument("path")
    s = sub.add_parser("section")
    s.add_argument("path", nargs="?", default="")
    w = sub.add_parser("set")
    w.add_argument("path")
    w.add_argument("value")
    d = sub.add_parser("delete")
    d.add_argument("path")
    a = ap.parse_args(argv)
    store = load_json(a.file)
    try:
        if a.cmd == "get":
            print(json.dumps(store.get(a.path), sort_keys=True))
        elif a.cmd == "section":
            print(json.dumps(store.section(a.path), indent=2, sort_keys=True))
        elif a.cmd == "set":
            store.set(a.path, _parse_value(a.value))
            dump_json(store, a.file)
        elif a.cmd == "delete":
            store.delete(a.path)
            dump_json(store, a.file)
    except (KeyError, TypeError, ValueError) as e:
        print("error: %s" % (e.args[0] if e.args else e), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
