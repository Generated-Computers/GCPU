"""Command line: python3 -m members --db PATH {add,find,list} ..."""
import argparse
import sys

from . import store


def _fmt(m):
    return "%d\t%s\t%s\t%s" % (m["id"], m["email"], m["name"], m["joined"])


def main(argv=None):
    ap = argparse.ArgumentParser(prog="members")
    ap.add_argument("--db", default="members.db", help="database file (default: members.db)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("add", help="add a member")
    p.add_argument("email")
    p.add_argument("name")
    p.add_argument("--joined", default="2026-01-01", help="join date, YYYY-MM-DD")
    p = sub.add_parser("find", help="look a member up by email")
    p.add_argument("email")
    p = sub.add_parser("list", help="list members")
    p.add_argument("--since", help="only members who joined on or after this date")
    args = ap.parse_args(argv)

    conn = store.connect(args.db)
    try:
        if args.cmd == "add":
            print(store.add_member(conn, args.email, args.name, args.joined))
        elif args.cmd == "find":
            m = store.find_by_email(conn, args.email)
            if m is None:
                print("no member with email %s" % args.email.strip(), file=sys.stderr)
                return 1
            print(_fmt(m))
        else:
            for m in store.list_members(conn, args.since):
                print(_fmt(m))
    finally:
        conn.close()
    return 0
