"""Holiday list parsing."""
import datetime

ONE_DAY = datetime.timedelta(days=1)
SATURDAY = 5
SUNDAY = 6


def observed_date(day):
    """The day a holiday is observed: Saturday -> preceding Friday, Sunday -> following Monday."""
    weekday = day.weekday()
    if weekday == SATURDAY:
        return day - ONE_DAY
    if weekday == SUNDAY:
        return day + ONE_DAY
    return day


def parse_holidays(text, observed=False):
    """Parse 'YYYY-MM-DD [name]' lines into {date: name} (see README)."""
    result = {}
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        date_text, _, name = line.partition(" ")
        try:
            day = datetime.datetime.strptime(date_text, "%Y-%m-%d").date()
        except ValueError:
            raise ValueError("line %d: bad date %r" % (lineno, date_text))
        name = name.strip() or "holiday"
        result[day] = name
        if observed:
            obs = observed_date(day)
            if obs != day:
                result.setdefault(obs, name + " (observed)")
    return result
