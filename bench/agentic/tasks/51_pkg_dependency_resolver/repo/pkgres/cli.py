"""python3 -m pkgres [--index FILE] COMMAND ..."""
import argparse
import sys

from .errors import IndexFormatError, RequirementError, UnknownPackage
from .index import load_index


def build_parser():
    ap = argparse.ArgumentParser(prog="pkgres", description="query the package index")
    ap.add_argument("--index", default="data/index.json", help="index file (default: data/index.json)")
    sub = ap.add_subparsers(dest="cmd")
    sub.required = True
    p = sub.add_parser("versions", help="list the versions of a package, highest first")
    p.add_argument("name")
    p = sub.add_parser("deps", help="list the requirements of one version of a package")
    p.add_argument("name")
    p.add_argument("version")
    return ap


def cmd_versions(index, args):
    for v in index.versions(args.name):
        print(v)
    return 0


def cmd_deps(index, args):
    for r in index.requires(args.name, args.version):
        print(r.text)
    return 0


COMMANDS = {"versions": cmd_versions, "deps": cmd_deps}


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        index = load_index(args.index)
        return COMMANDS[args.cmd](index, args)
    except (IndexFormatError, RequirementError, OSError) as e:
        print("error: %s" % e, file=sys.stderr)
        return 2
    except UnknownPackage as e:
        print("error: %s" % e, file=sys.stderr)
        return 1
