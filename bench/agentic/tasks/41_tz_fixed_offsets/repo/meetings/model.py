from datetime import timedelta


class Meeting(object):
    """A meeting; `start` is an aware datetime in the organizer's offset."""

    def __init__(self, title, start, minutes):
        if start.tzinfo is None:
            raise ValueError("meeting start must be timezone-aware")
        if minutes <= 0:
            raise ValueError("duration must be positive")
        self.title = title
        self.start = start
        self.minutes = minutes

    @property
    def end(self):
        return self.start + timedelta(minutes=self.minutes)

    def __repr__(self):
        return "Meeting(%r, %s, %d)" % (self.title, self.start.isoformat(), self.minutes)
