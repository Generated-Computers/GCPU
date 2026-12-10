"""Sliding-window rate limit for job launches."""
import time

from jobctl.durations import parse_duration


class RateWindow:
    """Allow at most `limit` events within any sliding `window` (a duration string)."""

    def __init__(self, limit, window="1m", clock=time.time):
        self.limit = limit
        self.window = parse_duration(window).total_seconds()
        self.clock = clock
        self.events = []

    def allow(self):
        """Record an event and return True if it is within the limit, else return False (not recorded)."""
        now = self.clock()
        cutoff = now - self.window
        self.events = [t for t in self.events if t > cutoff]
        if len(self.events) >= self.limit:
            return False
        self.events.append(now)
        return True
