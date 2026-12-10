"""bugbox list [--status open|closed|all] [--assignee NAME] [--label LABEL] [--priority P]
           [--sort id|title|priority] [--json]"""
import json

from .. import storage
from ..table import format_table
from ..models import PRIORITIES
from ..validation import check_choice, check_priority

NAME = "list"
HELP = "list issues"
STATUS_FILTERS = ("open", "closed", "all")
SORT_KEYS = {
    "id": lambda i: i.id,
    "title": lambda i: (i.title.lower(), i.id),
    "priority": lambda i: (-PRIORITIES.index(i.priority), i.id),   # urgent first
}


def add_arguments(p):
    p.add_argument("--status", default="open", help="open (default), closed or all")
    p.add_argument("--assignee", help="only issues assigned to NAME")
    p.add_argument("--label", help="only issues with this label")
    p.add_argument("--priority", help="only issues with this priority")
    p.add_argument("--sort", default="id", help="id (default), title or priority")
    p.add_argument("--json", action="store_true", help="print one JSON object per line")


def run(args, out):
    status = check_choice(args.status, STATUS_FILTERS, "status")
    sort = check_choice(args.sort, tuple(SORT_KEYS), "sort key")
    priority = check_priority(args.priority) if args.priority is not None else None
    issues = [i for i in storage.load(args.db)
              if (status == "all" or i.status == status)
              and (args.assignee is None or i.assignee == args.assignee)
              and (args.label is None or args.label in i.labels)
              and (priority is None or i.priority == priority)]
    issues.sort(key=SORT_KEYS[sort])
    if args.json:
        for issue in issues:
            print(json.dumps(issue.to_dict()), file=out)
        return
    if not issues:
        print("no issues", file=out)
        return
    rows = [[str(i.id), i.status, i.priority, i.assignee or "-", ", ".join(i.labels) or "-", i.title]
            for i in issues]
    print(format_table(["ID", "STATUS", "PRIORITY", "ASSIGNEE", "LABELS", "TITLE"], rows), file=out)
