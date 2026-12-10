"""Command line interface: python3 -m bmlib <command> ..."""
import argparse
import os
import sys

from .export import EXPORTERS, FORMATS
from .formatting import format_list
from .store import Store
from .tags import normalize_tag


def build_parser():
    ap = argparse.ArgumentParser(prog="bm", description="a tiny bookmark manager")
    ap.add_argument("--db", default=os.environ.get("BM_DB", "bookmarks.json"), help="bookmark file")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("add", help="add a bookmark")
    p.add_argument("url")
    p.add_argument("--title", default="")
    p.add_argument("--tag", action="append", default=[])

    p = sub.add_parser("list", help="list bookmarks")
    p.add_argument("--tag", default=None)

    for name in ("tag", "untag"):
        p = sub.add_parser(name, help="%s a bookmark" % name)
        p.add_argument("id", type=int)
        p.add_argument("tag")

    p = sub.add_parser("rm", help="remove a bookmark")
    p.add_argument("id", type=int)

    p = sub.add_parser("export", help="export bookmarks as json, csv or markdown")
    p.add_argument("--format", choices=FORMATS, default="json")
    p.add_argument("--tag", default=None)
    p.add_argument("-o", "--output", default=None, help="write to FILE instead of stdout")
    return ap


def cmd_add(store, a):
    b = store.add(a.url, a.title, a.tag)
    store.save()
    print("added %d" % b.id)


def cmd_list(store, a):
    items = store.with_tag(a.tag) if a.tag else store.all()
    sys.stdout.write(format_list(items))


def cmd_tag(store, a):
    b = store.get(a.id)
    b.tags = sorted(set(b.tags) | {normalize_tag(a.tag)})
    store.save()


def cmd_untag(store, a):
    b = store.get(a.id)
    b.tags = [t for t in b.tags if t != normalize_tag(a.tag)]
    store.save()


def cmd_rm(store, a):
    store.remove(a.id)
    store.save()


def cmd_export(store, a):
    if a.tag is not None:
        items = store.with_tag(a.tag)
        if not items:
            raise ValueError("no bookmarks with tag %r" % normalize_tag(a.tag))
    else:
        items = store.all()
    text = EXPORTERS[a.format](items)
    if a.output is None:
        sys.stdout.write(text)
        return
    with open(a.output, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    print("exported %d bookmarks to %s" % (len(items), a.output))


COMMANDS = {"add": cmd_add, "list": cmd_list, "tag": cmd_tag, "untag": cmd_untag, "rm": cmd_rm,
            "export": cmd_export}


def main(argv=None):
    a = build_parser().parse_args(argv)
    try:
        store = Store(a.db)
        COMMANDS[a.cmd](store, a)
    except (KeyError, ValueError) as e:
        print("error: %s" % (e.args[0] if e.args else e), file=sys.stderr)
        return 1
    return 0
