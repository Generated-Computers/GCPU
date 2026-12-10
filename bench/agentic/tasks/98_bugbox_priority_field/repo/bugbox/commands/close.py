"""bugbox close ID"""
from .. import storage

NAME = "close"
HELP = "close an issue"


def add_arguments(p):
    p.add_argument("id", type=int)


def run(args, out):
    issues = storage.load(args.db)
    issue = storage.get(issues, args.id)
    issue.status = "closed"
    storage.save(args.db, issues)
    print("closed #%d" % issue.id, file=out)
