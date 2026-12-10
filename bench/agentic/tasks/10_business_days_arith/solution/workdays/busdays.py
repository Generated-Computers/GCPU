"""Business-day arithmetic over a weekend definition and a holiday set."""
import datetime

ONE_DAY = datetime.timedelta(days=1)


class BusinessCalendar(object):
    def __init__(self, holidays=(), weekend=(5, 6)):
        self.holidays = frozenset(holidays)
        self.weekend = frozenset(weekend)
        if not self.weekend <= set(range(7)):
            raise ValueError("weekend days must be date.weekday() numbers 0..6")
        if len(self.weekend) == 7:
            raise ValueError("at least one day of the week must be a working day")

    def is_business_day(self, day):
        return day.weekday() not in self.weekend and day not in self.holidays

    def next_business_day(self, day):
        """The first business day strictly after `day`."""
        day += ONE_DAY
        while not self.is_business_day(day):
            day += ONE_DAY
        return day

    def previous_business_day(self, day):
        """The last business day strictly before `day`."""
        day -= ONE_DAY
        while not self.is_business_day(day):
            day -= ONE_DAY
        return day

    def add_business_days(self, day, n):
        """Move `n` business days away from `day` (see README for the exact rules)."""
        if n == 0:
            return day if self.is_business_day(day) else self.next_business_day(day)
        step = self.next_business_day if n > 0 else self.previous_business_day
        for _ in range(abs(n)):
            day = step(day)
        return day

    def business_days_between(self, start, end):
        """Business days d with start <= d < end (negative if end < start)."""
        if end < start:
            return -self.business_days_between(end, start)
        count = 0
        day = start
        while day < end:
            if self.is_business_day(day):
                count += 1
            day += ONE_DAY
        return count

    def business_days_in_month(self, year, month):
        first = datetime.date(year, month, 1)
        nxt = datetime.date(year + 1, 1, 1) if month == 12 else datetime.date(year, month + 1, 1)
        return self.business_days_between(first, nxt)
