class RetryError(Exception):
    """Every attempt failed."""

    def __init__(self, attempts, last_exception):
        self.attempts = attempts
        self.last_exception = last_exception
        Exception.__init__(self, "gave up after %d attempt(s): %r" % (attempts, last_exception))
