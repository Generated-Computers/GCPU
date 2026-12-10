"""Retry policies with exponential delays."""
from jobctl.durations import parse_duration


class RetryPolicy:
    def __init__(self, attempts=3, delay="1s", max_delay="1m"):
        self.attempts = attempts
        self.delay = parse_duration(delay).total_seconds()
        self.max_delay = parse_duration(max_delay).total_seconds()

    def delays(self):
        """Seconds (floats) to wait before each retry: delay, 2*delay, 4*delay, ... capped at max_delay."""
        return [float(min(self.delay * 2 ** i, self.max_delay)) for i in range(self.attempts - 1)]
