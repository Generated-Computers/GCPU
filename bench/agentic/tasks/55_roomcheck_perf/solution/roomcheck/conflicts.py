"""Finding double bookings."""
import heapq

from .model import Conflict, order_key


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
        active = []         # heap of (end, seq, booking) of bookings that started before the current one
        for seq, b in enumerate(sorted(items, key=order_key)):
            while active and active[0][0] <= b.start:
                heapq.heappop(active)
            for _, _, a in active:      # every active booking ends after b starts: an overlap
                conflicts.append(Conflict(room, a, b))
            heapq.heappush(active, (b.end, seq, b))
    conflicts.sort(key=lambda c: (c.room, order_key(c.first), order_key(c.second)))
    return conflicts
