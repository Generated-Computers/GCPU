"""Checks for user input. Every problem raises ValidationError; the CLI prints
`error: <message>` to stderr and exits with status 2."""
import re

from .models import PRIORITIES

TITLE_MAX = 80
LABEL_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


class ValidationError(Exception):
    pass


def check_choice(value, allowed, what):
    """Return value if it is one of `allowed`, else raise with the standard message:
    invalid <what> '<value>' (expected one of: a, b, c)"""
    if value not in allowed:
        raise ValidationError("invalid %s %r (expected one of: %s)" % (what, value, ", ".join(allowed)))
    return value


def check_priority(priority):
    return check_choice(priority, PRIORITIES, "priority")


def check_title(title):
    title = " ".join(title.split())
    if not title:
        raise ValidationError("title must not be empty")
    if len(title) > TITLE_MAX:
        raise ValidationError("title is longer than %d characters" % TITLE_MAX)
    return title


def check_label(label):
    if not LABEL_RE.match(label):
        raise ValidationError("invalid label %r (use lowercase letters, digits and -)" % label)
    return label


def check_assignee(name):
    if not NAME_RE.match(name):
        raise ValidationError("invalid assignee %r" % name)
    return name
