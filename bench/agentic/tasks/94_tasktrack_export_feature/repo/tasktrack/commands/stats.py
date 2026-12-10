"""Show how many tasks are open, done and overdue."""
import datetime

NAME = "stats"
HELP = "show task counts"


def configure(p):
    p.add_argument("--today", type=datetime.date.fromisoformat, default=None, metavar="YYYY-MM-DD",
                   help="reference date for 'overdue' (default: today)")


def run(args, store, out):
    today = args.today or datetime.date.today()
    open_tasks = store.select("open")
    overdue = [t for t in open_tasks if t.is_overdue(today)]
    out.write("open: %d\ndone: %d\noverdue: %d\n" % (len(open_tasks), len(store.select("done")), len(overdue)))
    return 0
