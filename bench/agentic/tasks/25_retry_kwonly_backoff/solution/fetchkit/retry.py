"""Retrying flaky calls."""
import time


def with_retry(func, attempts=3, *, delay=0.5, exceptions=(IOError,), backoff=1.0, sleep=time.sleep):
    """Call func() until it succeeds, at most `attempts` times.

    Exceptions in `exceptions` cause another attempt after sleep(delay); the delay
    is multiplied by `backoff` after every failed attempt. Other exceptions
    propagate immediately. The last failure is re-raised."""
    if attempts < 1:
        raise ValueError("attempts must be >= 1")
    for attempt in range(1, attempts + 1):
        try:
            return func()
        except exceptions:
            if attempt == attempts:
                raise
            sleep(delay)
            delay *= backoff
