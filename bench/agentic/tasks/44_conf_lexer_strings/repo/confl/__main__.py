import json
import sys

from . import ConfError, load


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python3 -m confl FILE", file=sys.stderr)
        return 2
    try:
        cfg = load(argv[0])
    except ConfError as e:
        print("%s: %s" % (argv[0], e), file=sys.stderr)
        return 1
    print(json.dumps(cfg, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
