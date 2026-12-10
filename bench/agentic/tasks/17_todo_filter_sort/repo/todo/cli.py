"""python3 -m todo [--file PATH] {add,done,rm,list} ..."""
import argparse
import sys

from .model import format_task
from .store import Store


def build_parser():
    ap = argparse.ArgumentParser(prog="todo")
    ap.add_argument("--file", default="todo.json", help="task file (default: todo.json)")
    sub = ap.add_subparsers(dest="cmd")
    sub.required = True
    a = sub.add_parser("add", help="add a task")
    a.add_argument("title")
    a.add_argument("-p", "--priority", type=int, default=2, choices=[1, 2, 3])
    a.add_argument("--due", default=None, metavar="YYYY-MM-DD")
    a.add_argument("--tag", action="append", default=[], dest="tags")
    d = sub.add_parser("done", help="mark a task as done")
    d.add_argument("id", type=int)
    r = sub.add_parser("rm", help="remove a task")
    r.add_argument("id", type=int)
    sub.add_parser("list", help="list tasks")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    store = Store(args.file)
    try:
        if args.cmd == "add":
            t = store.add(args.title, args.priority, args.due, args.tags)
            print("added %d" % t.id)
        elif args.cmd == "done":
            store.complete(args.id)
        elif args.cmd == "rm":
            store.remove(args.id)
        elif args.cmd == "list":
            tasks = store.all()
            for t in tasks:
                print(format_task(t))
            if not tasks:
                print("(no tasks)")
    except (KeyError, ValueError) as e:
        print("todo: %s" % (e.args[0] if e.args else e), file=sys.stderr)
        return 1
    return 0
