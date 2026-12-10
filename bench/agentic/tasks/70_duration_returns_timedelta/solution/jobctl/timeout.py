"""Deadlines for running jobs."""
import time

from jobctl.durations import parse_duration


class Deadline:
    """A point in time `timeout` (a duration string) from now, measured with `clock`."""

    def __init__(self, timeout, clock=time.monotonic):
        self.clock = clock
        self.expires_at = clock() + parse_duration(timeout).total_seconds()

    def remaining(self):
        """Seconds left as a float, never negative."""
        return max(0.0, self.expires_at - self.clock())

    def expired(self):
        return self.remaining() == 0.0
