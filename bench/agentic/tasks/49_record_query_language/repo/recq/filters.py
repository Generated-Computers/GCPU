"""The simple --eq FIELD=VALUE filter."""
from .fields import get_field


def parse_eq(text):
    """'role=admin' -> ('role', 'admin')."""
    field, sep, value = text.partition("=")
    if not sep or not field:
        raise ValueError("--eq expects FIELD=VALUE, got %r" % text)
    return field, value


def eq_filter(pairs):
    """Predicate: every (field, value) pair matches (the field is the string value)."""
    def pred(record):
        return all(get_field(record, f) == v for f, v in pairs)
    return pred
