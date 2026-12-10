"""Parsing cron expressions into Schedule objects."""
from .errors import CronError
from .fields import DAY_OF_WEEK, FIELDS, MONTH, MONTH_ABBR, WEEKDAY_ABBR
from .schedule import Schedule

MONTH_NAMES = {name.lower(): i + 1 for i, name in enumerate(MONTH_ABBR)}
WEEKDAY_NAMES = {name.lower(): i for i, name in enumerate(WEEKDAY_ABBR)}

MACROS = {
    "@yearly": "0 0 1 1 *",
    "@annually": "0 0 1 1 *",
    "@monthly": "0 0 1 * *",
    "@weekly": "0 0 * * 0",
    "@daily": "0 0 * * *",
    "@midnight": "0 0 * * *",
    "@hourly": "0 * * * *",
}


def _value(text, field):
    names = MONTH_NAMES if field is MONTH else WEEKDAY_NAMES if field is DAY_OF_WEEK else {}
    high = 7 if field is DAY_OF_WEEK else field.high
    if text.lower() in names:
        return names[text.lower()]
    if text.isdigit() and field.low <= int(text) <= high:
        return int(text)
    raise ValueError(text)


def parse_field(text, field):
    """Set of the values a field allows: lists of '*', 'N', 'A-B', '*/S', 'A-B/S'; month and weekday names."""
    values = set()
    try:
        for item in text.split(","):
            span, slash, step_text = item.partition("/")
            step = 1
            if slash:
                if not step_text.isdigit() or int(step_text) < 1:
                    raise ValueError(item)
                step = int(step_text)
            if span == "*":
                low, high = field.low, field.high
            elif "-" in span:
                a, _, b = span.partition("-")
                low, high = _value(a, field), _value(b, field)
                if low > high:
                    raise ValueError(item)
            elif slash:
                raise ValueError(item)
            else:
                low = high = _value(span, field)
            values.update(range(low, high + 1, step))
    except ValueError:
        raise CronError("invalid %s field: %r" % (field.name, text))
    if field is DAY_OF_WEEK and 7 in values:
        values.discard(7)
        values.add(0)
    return values


def parse(expr):
    """Parse a 5-field cron expression 'minute hour day-of-month month day-of-week' (or a macro such as
    '@daily') into a Schedule."""
    expr = expr.strip()
    if expr.startswith("@"):
        if expr not in MACROS:
            raise CronError("unknown macro %r" % expr)
        expr = MACROS[expr]
    parts = expr.split()
    if len(parts) != 5:
        raise CronError("expected 5 fields, got %d" % len(parts))
    sets = [parse_field(text, field) for text, field in zip(parts, FIELDS)]
    return Schedule(*sets, dom_restricted=parts[2] != "*", dow_restricted=parts[4] != "*")
