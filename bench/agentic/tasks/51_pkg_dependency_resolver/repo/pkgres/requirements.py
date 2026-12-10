"""Requirement strings: a package name optionally followed by a constraint, e.g. 'web>=2.0,<3' or 'log'."""
import re
from collections import namedtuple

from .constraints import Constraint
from .errors import RequirementError

_REQ = re.compile(r"\s*([a-z][a-z0-9_-]*)\s*(.*?)\s*")

Requirement = namedtuple("Requirement", "name constraint text")


def parse_requirement(text):
    """'web>=2.0,<3' -> Requirement('web', Constraint('>=2.0,<3'), 'web>=2.0,<3').

    Package names are lowercase: a letter followed by letters, digits, '_' or '-'.
    Raises RequirementError for invalid input."""
    m = _REQ.fullmatch(text)
    if not m:
        raise RequirementError("invalid requirement %r" % text)
    name, rest = m.group(1), m.group(2)
    if rest and rest[0] not in "=!<>":
        raise RequirementError("invalid requirement %r" % text)
    try:
        constraint = Constraint.parse(rest)
    except RequirementError:
        raise RequirementError("invalid requirement %r" % text)
    return Requirement(name, constraint, text.strip())
