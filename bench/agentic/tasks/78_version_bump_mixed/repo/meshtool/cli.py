import argparse

from . import __version__


def main(argv=None):
    ap = argparse.ArgumentParser(prog="meshtool")
    ap.add_argument("--version", action="version", version="meshtool " + __version__)
    ap.add_argument("command", choices=["info", "repair", "simplify"])
    ap.add_argument("file")
    args = ap.parse_args(argv)
    print("%s: %s" % (args.command, args.file))
    return 0
