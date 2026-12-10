# workdays

Business-day arithmetic with weekends and holiday lists (stdlib only).

```python
import datetime
from workdays import BusinessCalendar, parse_holidays

holidays = parse_holidays(open("examples/us-2024.txt").read(), observed=True)
cal = BusinessCalendar(holidays)
cal.add_business_days(datetime.date(2024, 7, 3), 1)      # 2024-07-05 (07-04 is a holiday)
cal.business_days_between(datetime.date(2024, 3, 4), datetime.date(2024, 3, 11))   # 5
```

## Semantics

- `is_business_day(d)`: `d` is not a weekend day (default Saturday/Sunday, `weekend=(5, 6)` using
  `date.weekday()` numbers) and not a holiday.
- `next_business_day(d)` / `previous_business_day(d)`: the first business day strictly after / before `d`.
- `add_business_days(d, n)`:
  - `n > 0`: the n-th business day after `d`; `n < 0`: the |n|-th business day before `d` (`d` itself never
    counts, whether or not it is a business day);
  - `n == 0`: `d` itself if it is a business day, otherwise the next business day.
- `business_days_between(start, end)`: the number of business days `d` with `start <= d < end`; when
  `end < start` it is `-business_days_between(end, start)`. So for any business day `d`,
  `business_days_between(d, add_business_days(d, n)) == n`.
- `business_days_in_month(year, month)`.

## Holiday files

`parse_holidays(text, observed=False)` reads lines `YYYY-MM-DD optional name` (`#` comments and blank lines are
ignored) into a dict `{date: name}`. With `observed=True`, a holiday on a Saturday is also observed on the
preceding Friday and a holiday on a Sunday on the following Monday (added as `"<name> (observed)"`);
`observed_date(d)` gives that day.

## CLI

```
python3 -m workdays add DATE N [--holidays FILE] [--observed]          # prints a YYYY-MM-DD date
python3 -m workdays between START END [--holidays FILE] [--observed]   # prints an integer
```

Run the tests with `python3 -m unittest discover -s tests`
