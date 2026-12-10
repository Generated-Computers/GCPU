# roomcheck

Finds double bookings in the meeting-room booking export.

```
$ python3 -m roomcheck data/sample.csv
11 bookings in 4 rooms, 5 conflicts
room Atlas: 2 conflicts
  r2 2024-03-04 10:00-11:00 overlaps r3 2024-03-04 10:30-12:00
  ...
```

* Input: CSV with the header `id,room,start,end`; times are `YYYY-MM-DDTHH:MM`; ids are unique.
* A booking occupies `[start, end)`: back-to-back bookings (09:00-10:00 and 10:00-11:00) do not conflict.
* Each conflict lists the booking that starts first (on equal starts: the smaller id) on the left. Rooms are
  sorted by name, conflicts by the first booking's (start, id), then the second booking's (start, id).
* Exit code: 0 = no conflicts, 2 = conflicts found, 1 = the file could not be read (`error: line N: ...`).

`tools/gen_bookings.py N` writes a synthetic export with N bookings (deterministic) for testing.
