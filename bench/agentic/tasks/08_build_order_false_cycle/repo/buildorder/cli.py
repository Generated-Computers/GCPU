"""python3 -m buildorder MANIFEST [--target NAME ...]"""
import argparse
import sys

from .graph import CycleError
from .manifest import ManifestError, load_manifest


def main(argv=None):
    ap = argparse.ArgumentParser(prog="buildorder", description="Print modules in build order.")
    ap.add_argument("manifest")
    ap.add_argument("--target", action="append", help="only build this module and its dependencies")
    args = ap.parse_args(argv)
    try:
        graph = load_manifest(args.manifest)
    except (OSError, ManifestError) as e:
        sys.stderr.write("error: %s\n" % e)
        return 2
    try:
        order = graph.build_order(args.target)
    except KeyError as e:
        sys.stderr.write("error: unknown module %s\n" % e)
        return 2
    except CycleError as e:
        sys.stderr.write("error: %s\n" % e)
        return 1
    for name in order:
        print(name)
    return 0
