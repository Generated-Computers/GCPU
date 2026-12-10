"""A parsed cron schedule and the search for the next matching times."""
from datetime import datetime, timedelta

from .errors import CronError
from .fields import cron_weekday

SEARCH_YEARS = 10


class Schedule(object):
    """The allowed values of each field (sets of ints; weekdays use 0 = Sunday).

    When both the day-of-month and the day-of-week field are restricted (not '*'), a day matches if either
    of them matches; otherwise both must match."""

    def __init__(self, minutes, hours, days, months, weekdays, dom_restricted=False, dow_restricted=False):
        self.minutes = sorted(minutes)
        self.hours = sorted(hours)
        self.days = frozenset(days)
        self.months = frozenset(months)
        self.weekdays = frozenset(weekdays)
        self.either_day = dom_restricted and dow_restricted

    def day_matches(self, day):
        """True if the schedule runs at some time on this date."""
        if day.month not in self.months:
            return False
        if self.either_day:
            return day.day in self.days or cron_weekday(day) in self.weekdays
        return day.day in self.days and cron_weekday(day) in self.weekdays

    def matches(self, dt):
        """True if the schedule runs at the minute of `dt` (seconds are ignored)."""
        return self.day_matches(dt.date()) and dt.hour in self.hours and dt.minute in self.minutes

    def next_after(self, after):
        """The first matching minute strictly after `after` (a naive datetime; seconds are ignored).

        Raises CronError('no matching time within 10 years') if there is none in the next 10 years."""
        start = after.replace(second=0, microsecond=0) + timedelta(minutes=1)
        first_day = start.date()
        day = first_day
        limit = first_day + timedelta(days=366 * SEARCH_YEARS)
        while day <= limit:
            if self.day_matches(day):
                for h in self.hours:
                    if day == first_day and h < start.hour:
                        continue
                    for m in self.minutes:
                        if day == first_day and h == start.hour and m < start.minute:
                            continue
                        return datetime(day.year, day.month, day.day, h, m)
            day += timedelta(days=1)
        raise CronError("no matching time within %d years" % SEARCH_YEARS)

    def next_runs(self, after, n=1):
        """The next `n` matching times strictly after `after`, in order."""
        out = []
        t = after
        for _ in range(n):
            t = self.next_after(t)
            out.append(t)
        return out
