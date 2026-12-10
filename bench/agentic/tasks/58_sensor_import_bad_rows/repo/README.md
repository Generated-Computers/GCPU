# sensorlog

Imports the temperature readings our gateways export and prints per-sensor statistics.

```
$ python3 -m sensorlog import data/readings.csv
```

## Input format

CSV with the header `timestamp,sensor,value`, one reading per row.

* **timestamp**: ISO 8601 date and time with a `T` or a space between them, e.g. `2024-03-01T10:15:00`.
  Seconds are required; an optional fraction of a second may follow (`10:15:00.250`, 1 to 6 digits).
  An optional UTC offset may follow: `Z`, `+HH:MM` or `-HH:MM`. A timestamp without an offset is UTC.
  All times are converted to UTC.
* **sensor**: the sensor id; surrounding spaces are ignored, it must not be empty.
* **value**: a finite decimal number with an optional sign and `.` or `,` as the decimal separator
  (`12.5`, `12,5`, `-0,75`, `7`); surrounding spaces are ignored. No thousands separators, no exponent,
  no `nan` / `inf`. (A value with a decimal comma must be quoted in the CSV: `"12,5"`.)

## Invalid rows

Rows that don't follow the format are skipped and the import goes on. Each skipped row is reported on stderr as
`line N: <reason>`, where N is the line number in the file (the header is line 1), with one of these reasons:

| reason | when |
|---|---|
| `wrong number of columns` | the row doesn't have exactly 3 fields |
| `bad timestamp '<text>'` | the timestamp field doesn't follow the format (or is not a real date/time) |
| `missing sensor` | the sensor field is empty |
| `bad value '<text>'` | the value field doesn't follow the format (this includes an empty value) |

The checks run in this order and only the first problem of a row is reported; `<text>` is the field exactly as
it appears in the CSV row (after CSV unquoting, before stripping spaces). Blank lines are ignored and not reported.

## Output

One line per sensor (sorted by sensor id): count, first and last reading time (UTC), min, max and mean value,
then a summary line. See `sensorlog/report.py` for the exact layout.
