"""bugbox edit ID [--title T] [--assignee NAME | --unassign] [--add-label L] [--remove-label L]
           [--priority P]"""
from .. import storage
from ..validation import ValidationError, check_assignee, check_label, check_priority, check_title

NAME = "edit"
HELP = "change an issue (only the given fields change)"


def add_arguments(p):
    p.add_argument("id", type=int)
    p.add_argument("--title")
    p.add_argument("--assignee")
    p.add_argument("--unassign", action="store_true")
    p.add_argument("--add-label", action="append", default=[])
    p.add_argument("--remove-label", action="append", default=[])
    p.add_argument("--priority", help="low, normal, high or urgent")


def run(args, out):
    if args.assignee and args.unassign:
        raise ValidationError("--assignee and --unassign exclude each other")
    title = check_title(args.title) if args.title is not None else None
    assignee = check_assignee(args.assignee) if args.assignee else None
    add = [check_label(label) for label in args.add_label]
    priority = check_priority(args.priority) if args.priority is not None else None
    issues = storage.load(args.db)
    issue = storage.get(issues, args.id)
    if title is not None:
        issue.title = title
    if assignee:
        issue.assignee = assignee
    if args.unassign:
        issue.assignee = None
    if priority is not None:
        issue.priority = priority
    issue.labels = sorted((set(issue.labels) | set(add)) - set(args.remove_label))
    storage.save(args.db, issues)
    print("updated #%d" % issue.id, file=out)
