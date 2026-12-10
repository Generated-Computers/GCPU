"""bugbox reopen ID"""
from .. import storage

NAME = "reopen"
HELP = "reopen a closed issue"


def add_arguments(p):
    p.add_argument("id", type=int)


def run(args, out):
    issues = storage.load(args.db)
    issue = storage.get(issues, args.id)
    issue.status = "open"
    storage.save(args.db, issues)
    print("reopened #%d" % issue.id, file=out)
