"""bugbox show ID"""
from .. import storage

NAME = "show"
HELP = "show one issue"


def add_arguments(p):
    p.add_argument("id", type=int)


def run(args, out):
    issue = storage.get(storage.load(args.db), args.id)
    print("#%d %s" % (issue.id, issue.title), file=out)
    print("Status: %s" % issue.status, file=out)
    print("Priority: %s" % issue.priority, file=out)
    print("Assignee: %s" % (issue.assignee or "-"), file=out)
    print("Labels: %s" % (", ".join(issue.labels) or "-"), file=out)
