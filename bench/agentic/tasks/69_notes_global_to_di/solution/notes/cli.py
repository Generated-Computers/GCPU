"""Command line interface: python -m notes [--db PATH] <command> ..."""
import argparse
import sys

from notes.config import default_db_path
from notes.db import Database
from notes.export import export_markdown
from notes.repo import NoteRepository


def format_line(note):
    line = "%3d  %s" % (note.id, note.title)
    if note.tags:
        line += "  [" + ", ".join(note.tags) + "]"
    return line


def build_parser():
    p = argparse.ArgumentParser(prog="notes", description="A tiny notes database.")
    p.add_argument("--db", metavar="PATH", help="database file (default: $NOTES_DB, else ~/.notes.db)")
    sub = p.add_subparsers(dest="command", metavar="COMMAND")
    sub.required = True
    a = sub.add_parser("add", help="add a note")
    a.add_argument("title")
    a.add_argument("--body", default="")
    a.add_argument("--tag", action="append", default=[], dest="tags", help="tag the note (repeatable)")
    ls = sub.add_parser("list", help="list notes")
    ls.add_argument("--tag", help="only notes with this tag")
    show = sub.add_parser("show", help="show one note")
    show.add_argument("id", type=int)
    rm = sub.add_parser("rm", help="delete a note")
    rm.add_argument("id", type=int)
    s = sub.add_parser("search", help="search titles and bodies")
    s.add_argument("query")
    sub.add_parser("export", help="print all notes as Markdown")
    return p


def run(args, repo):
    if args.command == "add":
        try:
            note_id = repo.add(args.title, args.body, args.tags)
        except ValueError as e:
            print("error: %s" % e, file=sys.stderr)
            return 2
        print("added note %d" % note_id)
    elif args.command == "list":
        for n in repo.list(args.tag):
            print(format_line(n))
    elif args.command == "show":
        n = repo.get(args.id)
        if n is None:
            print("note %d not found" % args.id, file=sys.stderr)
            return 1
        print("# " + n.title)
        if n.body:
            print()
            print(n.body)
        if n.tags:
            print()
            print("tags: " + ", ".join(n.tags))
    elif args.command == "rm":
        if not repo.delete(args.id):
            print("note %d not found" % args.id, file=sys.stderr)
            return 1
        print("deleted note %d" % args.id)
    elif args.command == "search":
        for n in repo.search(args.query):
            print(format_line(n))
    elif args.command == "export":
        sys.stdout.write(export_markdown(repo))
    return 0


def main(argv=None):
    args = build_parser().parse_args(argv)
    with Database(args.db or default_db_path()) as db:
        return run(args, NoteRepository(db))
