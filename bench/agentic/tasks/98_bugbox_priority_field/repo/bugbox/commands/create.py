"""bugbox create TITLE [--assignee NAME] [--label LABEL ...]"""
from .. import storage
from ..models import Issue
from ..validation import check_assignee, check_label, check_title

NAME = "create"
HELP = "open a new issue"


def add_arguments(p):
    p.add_argument("title")
    p.add_argument("--assignee", help="who works on it")
    p.add_argument("--label", action="append", default=[], dest="labels",
                   help="add a label (repeatable)")


def run(args, out):
    title = check_title(args.title)
    assignee = check_assignee(args.assignee) if args.assignee else None
    labels = sorted({check_label(label) for label in args.labels})
    issues = storage.load(args.db)
    issue = Issue(storage.next_id(issues), title, assignee=assignee, labels=labels)
    issues.append(issue)
    storage.save(args.db, issues)
    print("created #%d" % issue.id, file=out)
