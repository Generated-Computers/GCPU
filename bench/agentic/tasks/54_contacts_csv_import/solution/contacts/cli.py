"""Command line interface: python3 -m contacts ..."""
import argparse
import csv
import os
import sys

from .format import contact_line
from .store import ContactStore, StoreError
from .validate import email_key, valid_email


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

    p = sub.add_parser("import", help="import contacts from a CSV file")
    p.add_argument("csvfile")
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


def cmd_import(store, args):
    with open(args.csvfile, encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, [])
        cols = {h.strip().lower(): i for i, h in reversed(list(enumerate(header)))}
        for need in ("name", "email"):
            if need not in cols:
                raise StoreError("missing column %r" % need)
        rows = []
        for row in reader:
            values = [v.strip() for v in row]
            if not any(values):
                continue

            def get(col):
                i = cols.get(col)
                return values[i] if i is not None and i < len(values) else ""
            rows.append((reader.line_num, get("name"), get("email"), get("phone")))
    seen = set(email_key(c["email"]) for c in store.contacts)
    new, skipped = [], []
    for line, name, email, phone in rows:
        if not name:
            raise StoreError("line %d: missing name" % line)
        if not valid_email(email):
            raise StoreError("line %d: invalid email %r" % (line, email))
        if email_key(email) in seen:
            skipped.append(email)
            continue
        seen.add(email_key(email))
        new.append({"name": name, "email": email, "phone": phone})
    for email in skipped:
        print("skipped duplicate: %s" % email)
    store.contacts.extend(new)
    store.save()
    print("imported %d contacts" % len(new))
    return 0


COMMANDS = {"add": cmd_add, "list": cmd_list, "find": cmd_find, "import": cmd_import}


def main(argv=None):
    args = build_parser().parse_args(argv)
    store = ContactStore(store_path(args))
    try:
        return COMMANDS[args.cmd](store, args)
    except StoreError as e:
        print("error: %s" % e, file=sys.stderr)
        return 1
