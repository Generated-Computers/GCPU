"""The database: a JSON-lines file, one issue per line, sorted by id."""
import json
import os

from .models import Issue

DEFAULT_DB = os.path.join("data", "issues.jsonl")


class StorageError(Exception):
    pass


class NotFound(Exception):
    def __init__(self, issue_id):
        super().__init__("issue #%d not found" % issue_id)


def load(path):
    """All issues in the file (an empty list if it doesn't exist yet)."""
    if not os.path.exists(path):
        return []
    issues = []
    with open(path, encoding="utf-8") as fh:
        for no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                issues.append(Issue.from_dict(json.loads(line)))
            except (ValueError, KeyError, TypeError) as e:
                raise StorageError("%s:%d: bad record (%s)" % (path, no, e))
    return issues


def save(path, issues):
    """Rewrite the whole file atomically."""
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for issue in sorted(issues, key=lambda i: i.id):
            fh.write(json.dumps(issue.to_dict()) + "\n")
    os.replace(tmp, path)


def next_id(issues):
    return max((i.id for i in issues), default=0) + 1


def get(issues, issue_id):
    for issue in issues:
        if issue.id == issue_id:
            return issue
    raise NotFound(issue_id)
