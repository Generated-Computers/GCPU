"""python3 -m deployer plan|check FILE"""
import argparse
import json
import sys

from .config import apply_defaults, read_json
from .plan import make_plan
from .validate import validate


class InputError(Exception):
    pass


def _read(path):
    try:
        return read_json(path)
    except FileNotFoundError:
        raise InputError("%s: file not found" % path)
    except json.JSONDecodeError as e:
        raise InputError("%s: invalid JSON at line %d column %d" % (path, e.lineno, e.colno))


def _report(errors):
    for e in errors:
        print(e)
    print("found %d error%s" % (len(errors), "" if len(errors) == 1 else "s"))


def cmd_check(path):
    errors = validate(_read(path))
    if errors:
        _report(errors)
        return 1
    print("%s: OK" % path)
    return 0


def cmd_plan(path):
    raw = _read(path)
    errors = validate(raw)
    if errors:
        _report(errors)
        return 1
    for line in make_plan(apply_defaults(raw)):
        print(line)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="deployer")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="print the rollout plan of a config")
    p.add_argument("file")
    p = sub.add_parser("check", help="validate a config")
    p.add_argument("file")
    a = ap.parse_args(argv)
    try:
        return cmd_plan(a.file) if a.cmd == "plan" else cmd_check(a.file)
    except InputError as e:
        print("error: %s" % e, file=sys.stderr)
        return 2
