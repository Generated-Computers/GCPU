"""The retry loop."""
import time

from .errors import RetryError
from .policy import RetryPolicy


def call_with_retry(fn, policy=None, sleep=time.sleep, on_retry=None, args=(), kwargs=None):
    """Call fn(*args, **kwargs) until it succeeds or policy.max_attempts calls have failed."""
    policy = policy if policy is not None else RetryPolicy()
    kwargs = kwargs or {}
    last_exc = None
    for attempt in range(1, policy.max_attempts + 1):
        try:
            return fn(*args, **kwargs)
        except policy.retry_on as exc:
            last_exc = exc
            if attempt == policy.max_attempts:
                break
            delay = policy.backoff.delay(attempt)
            if on_retry is not None:
                on_retry(attempt, exc, delay)
            sleep(delay)
    raise RetryError(policy.max_attempts, last_exc) from last_exc
