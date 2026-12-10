import argparse
import json
import sys

from .dotenv import dumps, loads
from .flatten import flatten
from .unflatten import unflatten


def main(argv=None):
    ap = argparse.ArgumentParser(prog="envmap")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, help_ in [("flatten", "JSON config -> .env lines"), ("unflatten", ".env file -> JSON config"),
                        ("check", "does the JSON config survive flatten + unflatten?")]:
        p = sub.add_parser(name, help=help_)
        p.add_argument("file")
        p.add_argument("--prefix", default="APP")
    a = ap.parse_args(argv)
    with open(a.file, encoding="utf-8") as f:
        text = f.read()
    try:
        if a.cmd == "flatten":
            sys.stdout.write(dumps(flatten(json.loads(text), a.prefix)))
        elif a.cmd == "unflatten":
            print(json.dumps(unflatten(loads(text), a.prefix), indent=2))
        else:
            cfg = json.loads(text)
            back = unflatten(loads(dumps(flatten(cfg, a.prefix))), a.prefix)
            if back != cfg:
                print("round-trip mismatch")
                return 1
            print("ok")
    except (TypeError, ValueError) as e:
        print("error: %s" % e, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
