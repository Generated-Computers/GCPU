"""Command line interface: python3 -m contacts ..."""
import argparse
import os
import sys

from .format import contact_line
from .store import ContactStore, StoreError


def build_parser():
    ap = argparse.ArgumentParser(prog="contacts", description="tiny JSON address book")
    ap.add_argument("--file", default=None, help="store file (default: $CONTACTS_FILE or contacts.json)")
    sub = ap.add_subparsers(dest="cmd")
    sub.required = True

    p = sub.add_parser("add", help="add a contact")
    p.add_argument("name")
    p.add_argument("email")
    p.add_argument("--phone", default="")

    sub.add_parser("list", help="list all contacts")

    p = sub.add_parser("find", help="find contacts by name or email")
    p.add_argument("text")
    return ap


def store_path(args):
    return args.file or os.environ.get("CONTACTS_FILE") or "contacts.json"


def cmd_add(store, args):
    store.add(args.name, args.email, args.phone)
    store.save()
    return 0


def cmd_list(store, args):
    for c in store.contacts:
        print(contact_line(c))
    return 0


def cmd_find(store, args):
    for c in store.find(args.text):
        print(contact_line(c))
    return 0


COMMANDS = {"add": cmd_add, "list": cmd_list, "find": cmd_find}


def main(argv=None):
    args = build_parser().parse_args(argv)
    store = ContactStore(store_path(args))
    try:
        return COMMANDS[args.cmd](store, args)
    except StoreError as e:
        print("error: %s" % e, file=sys.stderr)
        return 1
