"""List tasks (open ones unless --status says otherwise)."""
from ..formatting import format_task

NAME = "list"
HELP = "list tasks"


def configure(p):
    p.add_argument("--status", choices=("open", "done", "all"), default="open",
                   help="which tasks to show (default: open)")
    p.add_argument("--tag", help="only tasks with this tag")


def run(args, store, out):
    tasks = store.select(args.status)
    if args.tag:
        tasks = [t for t in tasks if args.tag in t.tags]
    for t in tasks:
        out.write(format_task(t) + "\n")
    if not tasks:
        out.write("no tasks\n")
    return 0
