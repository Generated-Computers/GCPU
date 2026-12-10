"""@retry decorator."""
import functools
import time

from .policy import Backoff, RetryPolicy
from .runner import call_with_retry


def retry(max_attempts=3, retry_on=Exception, base=0.5, factor=2.0, max_delay=30.0, sleep=None, on_retry=None):
    policy = RetryPolicy(max_attempts=max_attempts, backoff=Backoff(base, factor, max_delay), retry_on=retry_on)

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            return call_with_retry(fn, policy, sleep=sleep or time.sleep, on_retry=on_retry,
                                   args=args, kwargs=kwargs)
        wrapper.retry_policy = policy
        return wrapper
    return decorator
