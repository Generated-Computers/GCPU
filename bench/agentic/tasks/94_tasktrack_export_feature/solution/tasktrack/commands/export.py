"""Export tasks as CSV or JSON, sorted by id."""
import csv
import json

NAME = "export"
HELP = "export tasks as CSV or JSON"

FIELDS = ("id", "title", "status", "due", "tags")


def configure(p):
    p.add_argument("--format", required=True, choices=("csv", "json"), help="output format")
    p.add_argument("--status", choices=("open", "done", "all"), default="all",
                   help="which tasks to export (default: all)")
    p.add_argument("--output", metavar="FILE", help="write to FILE instead of stdout")


def render(tasks, fmt):
    if fmt == "json":
        return json.dumps([t.to_dict() for t in tasks], indent=2) + "\n"
    import io
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(FIELDS)
    for t in tasks:
        w.writerow([t.id, t.title, t.status, t.due or "", ";".join(t.tags)])
    return buf.getvalue()


def run(args, store, out):
    text = render(store.select(args.status), args.format)
    if args.output:
        with open(args.output, "w", encoding="utf-8", newline="") as f:
            f.write(text)
    else:
        out.write(text)
    return 0
