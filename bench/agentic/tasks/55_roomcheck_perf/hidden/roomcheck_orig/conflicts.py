"""Finding double bookings."""
from .model import Conflict, order_key, overlaps


def by_room(bookings):
    """{room: [bookings in input order]}"""
    rooms = {}
    for b in bookings:
        rooms.setdefault(b.room, []).append(b)
    return rooms


def find_conflicts(bookings):
    """All pairs of overlapping bookings of the same room, as Conflicts.

    Sorted by room, then by (start, id) of the first booking, then (start, id) of the second one."""
    conflicts = []
    for room, items in by_room(bookings).items():
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i], items[j]
                if overlaps(a, b):
                    if order_key(b) < order_key(a):
                        a, b = b, a
                    conflicts.append(Conflict(room, a, b))
    conflicts.sort(key=lambda c: (c.room, order_key(c.first), order_key(c.second)))
    return conflicts
