"""Rule registry. A rule is a Rule subclass decorated with @register; it is registered when its module is
imported, and lintkit/rules/__init__.py imports every rule module."""
import re

CODE_RE = re.compile(r"^LK\d{3}$")
NAME_RE = re.compile(r"^[a-z][a-z0-9]*(-[a-z0-9]+)*$")

_RULES = {}


class Rule:
    """Base class: set `code`, `name` and `summary`, and override check_line() or check_text()."""
    code = None
    name = None
    summary = None

    def check_line(self, lineno, line):
        """Yield (col, message) for each problem in `line` (without its line ending); col is 1-based."""
        return ()

    def check_text(self, text):
        """Yield (line, col, message) for the whole text; by default runs check_line() on every line."""
        for lineno, line in enumerate(text.splitlines(), 1):
            for col, message in self.check_line(lineno, line):
                yield lineno, col, message


def register(cls):
    """Class decorator that adds a rule to the registry (validates code, name and summary)."""
    if not CODE_RE.match(cls.code or ""):
        raise ValueError("bad rule code %r" % (cls.code,))
    if not NAME_RE.match(cls.name or ""):
        raise ValueError("bad rule name %r" % (cls.name,))
    if not cls.summary:
        raise ValueError("rule %s has no summary" % cls.code)
    if cls.code in _RULES and _RULES[cls.code] is not cls:
        raise ValueError("duplicate rule code %s" % cls.code)
    _RULES[cls.code] = cls
    return cls


def all_rules():
    """All registered rule classes, sorted by code."""
    from . import rules  # noqa: F401  (importing the package registers the rules)
    return [_RULES[c] for c in sorted(_RULES)]


def get(code):
    for cls in all_rules():
        if cls.code == code:
            return cls
    raise KeyError(code)
