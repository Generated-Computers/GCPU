import argparse
import sys

from . import AccountError, search, storage


def main(argv=None):
    ap = argparse.ArgumentParser(prog="accounts")
    ap.add_argument("--db", default="users.json")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("add")
    p.add_argument("name")
    p.add_argument("email")
    p = sub.add_parser("show")
    p.add_argument("name")
    p = sub.add_parser("search")
    p.add_argument("text")
    a = ap.parse_args(argv)
    reg = storage.load(a.db)
    try:
        if a.cmd == "add":
            u = reg.register(a.name, a.email)
            storage.save(reg, a.db)
            print("added %s" % u.display)
        elif a.cmd == "show":
            u = reg.get(a.name)
            print("%s <%s>" % (u.display, u.email))
        else:
            for u in search(reg, a.text):
                print(u.display)
    except AccountError as e:
        print("error: %s" % e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
