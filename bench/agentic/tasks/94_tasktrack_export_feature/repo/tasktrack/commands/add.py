"""Add a new open task."""
from ..models import parse_due

NAME = "add"
HELP = "add a new task"


def configure(p):
    p.add_argument("title", help="task title")
    p.add_argument("--due", type=parse_due, metavar="YYYY-MM-DD", help="due date")
    p.add_argument("--tag", dest="tags", action="append", default=[], metavar="TAG",
                   help="tag (repeat for several)")


def run(args, store, out):
    title = args.title.strip()
    if not title:
        out.write("tasktrack: empty title\n")
        return 1
    t = store.add(title, args.due, args.tags)
    store.save()
    out.write("added task %d\n" % t.id)
    return 0
