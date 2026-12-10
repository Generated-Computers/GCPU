"""The five fields of a cron expression."""
from collections import namedtuple

Field = namedtuple("Field", "name low high")

MINUTE = Field("minute", 0, 59)
HOUR = Field("hour", 0, 23)
DAY_OF_MONTH = Field("day-of-month", 1, 31)
MONTH = Field("month", 1, 12)
DAY_OF_WEEK = Field("day-of-week", 0, 6)      # 0 = Sunday

FIELDS = (MINUTE, HOUR, DAY_OF_MONTH, MONTH, DAY_OF_WEEK)

# Used for output (locale independent).
WEEKDAY_ABBR = ("Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat")
MONTH_ABBR = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def cron_weekday(day):
    """Cron day of week of a date: 0 = Sunday ... 6 = Saturday."""
    return (day.weekday() + 1) % 7
