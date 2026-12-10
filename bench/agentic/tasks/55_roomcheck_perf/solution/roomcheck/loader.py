"""Loading bookings from the CSV export (header: id,room,start,end)."""
import csv

from .model import Booking
from .timefmt import parse_time

HEADER = ["id", "room", "start", "end"]


class LoadError(Exception):
    pass


def load_bookings(path):
    """List of Bookings in file order. Raises LoadError('line N: ...') for invalid rows:
    wrong field count, bad times, end not after start, or an id that was already used."""
    bookings = []
    seen_ids = set()
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None or [h.strip() for h in header] != HEADER:
            raise LoadError("line 1: expected header %s" % ",".join(HEADER))
        for row in reader:
            line = reader.line_num
            if not row:
                continue
            if len(row) != 4:
                raise LoadError("line %d: expected 4 fields, got %d" % (line, len(row)))
            bid, room, start, end = (x.strip() for x in row)
            if bid in seen_ids:
                raise LoadError("line %d: duplicate id %r" % (line, bid))
            seen_ids.add(bid)
            try:
                start_dt, end_dt = parse_time(start), parse_time(end)
            except ValueError as e:
                raise LoadError("line %d: %s" % (line, e))
            if end_dt <= start_dt:
                raise LoadError("line %d: booking %s does not end after it starts" % (line, bid))
            bookings.append(Booking(bid, room, start_dt, end_dt))
    return bookings
