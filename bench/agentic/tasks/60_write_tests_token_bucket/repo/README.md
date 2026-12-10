# throttle

Rate limiting for the public API.

* `throttle.TokenBucket(rate, capacity, clock=time.monotonic)` (`throttle/bucket.py`): a token bucket with
  `allow(cost=1)`, `wait_time(cost=1)` and the `tokens` property. See its docstrings for the exact rules.
* `throttle.KeyedLimiter(rate, capacity, ...)` (`throttle/limiter.py`): one bucket per client key, plus
  `retry_after()` for the `Retry-After` header.

The clock is injectable, so tests never sleep: `tests/clock.py` has a `FakeClock` you can advance by hand.

Tests: `python3 -m unittest discover -s tests`.
