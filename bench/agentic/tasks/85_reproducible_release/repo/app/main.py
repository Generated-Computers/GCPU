import sys

from .core.engine import render


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    for item in argv:
        print(render(item))
