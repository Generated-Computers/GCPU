"""Bookings of meeting rooms."""
from collections import namedtuple

# start/end are naive datetimes; a booking occupies the half-open interval [start, end).
Booking = namedtuple("Booking", "id room start end")

# A double booking: `first` is the booking that starts earlier (on equal starts: the smaller id).
Conflict = namedtuple("Conflict", "room first second")


def overlaps(a, b):
    """True if two bookings of the same room overlap (touching bookings, 9:00-10:00 and 10:00-11:00, don't)."""
    return a.room == b.room and a.start < b.end and b.start < a.end


def order_key(b):
    return (b.start, b.id)
