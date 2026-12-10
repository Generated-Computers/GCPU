"""Mark one or more tasks as done."""
import sys

NAME = "done"
HELP = "mark tasks as done"


def configure(p):
    p.add_argument("ids", type=int, nargs="+", metavar="ID", help="task id(s)")


def run(args, store, out):
    rc = 0
    for i in args.ids:
        try:
            t = store.get(i)
        except KeyError:
            sys.stderr.write("tasktrack: no task %d\n" % i)
            rc = 1
            continue
        t.status = "done"
        out.write("done: %d %s\n" % (t.id, t.title))
    store.save()
    return rc
