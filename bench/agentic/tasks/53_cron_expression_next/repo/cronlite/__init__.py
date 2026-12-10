"""cronlite: parse cron expressions and compute their next run times (see README.md)."""
from .errors import CronError
from .parser import parse
from .schedule import Schedule


def next_runs(expr, after, n=1):
    """The next `n` run times of cron expression `expr` strictly after the naive datetime `after`."""
    return parse(expr).next_runs(after, n)


__all__ = ["CronError", "Schedule", "next_runs", "parse"]
