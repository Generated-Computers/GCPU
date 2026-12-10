"""Version constraints such as '>=1.2,<2.0' (all comma-separated clauses must hold)."""
import operator
import re

from .errors import RequirementError, VersionError
from .version import parse_version

_OPS = {
    "==": operator.eq,
    "!=": operator.ne,
    ">=": operator.ge,
    "<=": operator.le,
    ">": operator.gt,
    "<": operator.lt,
}
_CLAUSE = re.compile(r"\s*(==|!=|>=|<=|>|<)\s*([0-9][0-9.]*)\s*")


class Constraint(object):
    """A conjunction of clauses; the empty constraint allows every version."""

    def __init__(self, clauses=()):
        self.clauses = list(clauses)    # [(op, version_tuple, version_text)]

    @classmethod
    def parse(cls, text):
        text = text.strip()
        if not text:
            return cls()
        clauses = []
        for part in text.split(","):
            m = _CLAUSE.fullmatch(part)
            if not m:
                raise RequirementError("invalid constraint %r" % text)
            try:
                v = parse_version(m.group(2))
            except VersionError:
                raise RequirementError("invalid constraint %r" % text)
            clauses.append((m.group(1), v, m.group(2)))
        return cls(clauses)

    def allows(self, version):
        """True if the version string satisfies every clause."""
        v = parse_version(version)
        return all(_OPS[op](v, bound) for op, bound, _ in self.clauses)

    def __str__(self):
        return ",".join(op + text for op, _, text in self.clauses)

    def __repr__(self):
        return "Constraint(%r)" % str(self)

    def __eq__(self, other):
        return isinstance(other, Constraint) and str(self) == str(other)

    def __hash__(self):
        return hash(str(self))
