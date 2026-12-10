# cronlite

Parses cron expressions and computes when they run next. Used by our job runner to show upcoming runs.

```
$ python3 -m cronlite next "30 9 * * *" --after "2025-01-06 10:00" -n 2
2025-01-07 09:30 Tue
2025-01-08 09:30 Wed
```

An expression has five whitespace-separated fields:

| field        | values            |
|--------------|-------------------|
| minute       | 0-59              |
| hour         | 0-23              |
| day-of-month | 1-31              |
| month        | 1-12              |
| day-of-week  | 0-6 (0 = Sunday)  |

Currently each field is either `*` (any value) or a single number.

## API

* `cronlite.parse(expr)` -> `Schedule`; raises `CronError` for invalid expressions:
  `expected 5 fields, got N` or `invalid <field> field: '<text>'` (the field as written).
* `Schedule.matches(dt)` -> whether it runs at that minute.
* `cronlite.next_runs(expr, after, n=1)` / `Schedule.next_runs(after, n)` -> the next `n` run times strictly
  after the naive datetime `after` (seconds are ignored). If nothing matches within 10 years it raises
  `CronError("no matching time within 10 years")`.

The CLI prints errors as `error: MESSAGE` and exits with 2.
