"""Command line:

    python3 -m notesapp.cli FILE add TITLE [--body TEXT] [--tags a,b] [--date YYYY-MM-DD]
    python3 -m notesapp.cli FILE list [--tag TAG] [--width N]
"""
import argparse
import sys

import notesapp.util.text as h
from notesapp.models import Note
from notesapp.render import render_list
from notesapp.store import NoteStore


def build_parser():
    p = argparse.ArgumentParser(prog="notes")
    p.add_argument("file")
    sub = p.add_subparsers(dest="cmd", required=True)
    add = sub.add_parser("add")
    add.add_argument("title")
    add.add_argument("--body", default="")
    add.add_argument("--tags", default="")
    add.add_argument("--date", default="2026-01-01")
    lst = sub.add_parser("list")
    lst.add_argument("--tag")
    lst.add_argument("--width", type=int, default=40)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    store = NoteStore(args.file)
    if args.cmd == "add":
        note = Note(args.title, args.body, h.parse_tags(args.tags), h.format_date(args.date))
        key = store.add(note)
        store.save()
        print(key)
    else:
        notes = store.by_tag(args.tag) if args.tag else list(store.notes.values())
        print(render_list(notes, args.width))
    return 0


if __name__ == "__main__":
    sys.exit(main())
