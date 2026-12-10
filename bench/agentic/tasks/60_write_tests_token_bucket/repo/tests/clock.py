"""A manual clock for tests: FakeClock() is callable like time.monotonic."""


class FakeClock(object):
    def __init__(self, now=0.0):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds

    def set(self, now):
        self.now = now
