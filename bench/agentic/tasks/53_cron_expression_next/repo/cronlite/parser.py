"""Parsing cron expressions into Schedule objects."""
from .errors import CronError
from .fields import FIELDS
from .schedule import Schedule


def parse_field(text, field):
    """Set of the values a field allows. Only '*' and a single number are supported so far."""
    if text == "*":
        return set(range(field.low, field.high + 1))
    if text.isdigit():
        value = int(text)
        if field.low <= value <= field.high:
            return {value}
    raise CronError("invalid %s field: %r" % (field.name, text))


def parse(expr):
    """Parse a 5-field cron expression 'minute hour day-of-month month day-of-week' into a Schedule."""
    parts = expr.split()
    if len(parts) != 5:
        raise CronError("expected 5 fields, got %d" % len(parts))
    sets = [parse_field(text, field) for text, field in zip(parts, FIELDS)]
    return Schedule(*sets)
