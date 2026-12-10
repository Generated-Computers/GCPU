# meetings

Small helper for a distributed team: reads a list of meetings and shows them in anyone's local time.
Only **fixed UTC offsets** are used (no time-zone database, no DST rules): everybody states their current offset.

## Offsets

* Accepted forms: `+HH:MM`, `-HH:MM`, `+HHMM`, `-HHMM`, `+HH`, `-HH` and `Z` (same as `+00:00`). The sign applies
  to the whole offset: `-03:30` is three and a half hours *behind* UTC, `-00:30` is half an hour behind UTC.
  Offsets must be less than 24 hours in absolute value and minutes must be below 60; anything else raises
  `ValueError`.
* `parse_offset(text)` returns a `datetime.timezone`.
* `format_offset(x)` takes a `timezone` or a `timedelta` and returns `+HH:MM` / `-HH:MM`; zero is `+00:00`.
  `format_offset(parse_offset(s))` gives the normalized form of `s`, e.g. `-0930` -> `-09:30`.

## Meetings file

One meeting per line, `#` starts a comment line:

    2024-03-04 09:00 -03:30 | 30 | Standup

i.e. the start in the organizer's local time and offset, the duration in minutes and the title.

## API

* `meetings.parse.read_meetings(path)` / `parse_line(line)` -> `Meeting(title, start, minutes)` where `start` is
  an aware `datetime` in the organizer's offset and `meeting.end` = start + duration.
* `meetings.convert.to_offset(dt, offset)` returns the **same instant** expressed in `offset` (a string or a
  `timezone`). Example: `2024-03-04 09:00 -03:30` is `2024-03-04 12:30 +00:00` and `2024-03-04 18:15 +05:45`.
* `meetings.fmt.format_dt(dt)` -> `"2024-03-04 09:00 -03:30"` (in the datetime's own offset).
* `meetings.agenda.agenda(meetings, day, offset)` returns the meetings whose start, expressed in `offset`,
  falls on the calendar date `day` (a `datetime.date`), ordered by start instant (ties by title), as strings
  `"HH:MM-HH:MM title"` with both times in `offset`.

## CLI

```
python3 -m meetings show FILE --tz OFFSET              # every meeting, as format_dt in OFFSET + two spaces + title
python3 -m meetings agenda FILE --date YYYY-MM-DD --tz OFFSET
```
