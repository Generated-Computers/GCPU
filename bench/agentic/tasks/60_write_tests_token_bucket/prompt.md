`throttle.TokenBucket` (`throttle/bucket.py`) has no tests yet. Please write unit tests for it in `tests/test_bucket.py` (stdlib `unittest`, so that `python3 -m unittest discover -s tests` runs them). Use the `FakeClock` from `tests/clock.py` instead of sleeping. Don't change anything in `throttle/`: the code is correct as it is, the tests are meant to catch future regressions. Cover each of these behaviours with at least one assertion:

1. `TokenBucket(rate, capacity, clock)` raises `ValueError` for `rate <= 0` or `capacity < 1`.
2. A new bucket starts full: without the clock moving it allows `capacity` requests of cost 1 in a row and then refuses.
3. Tokens come back at `rate` per second of clock time, but never more than `capacity`: after a long idle period, at most `capacity` requests pass in a row.
4. `allow(cost)` succeeds when at least `cost` tokens are available (exactly `cost` tokens is enough) and takes them; when it fails it returns `False` and takes nothing.
5. `allow()` and `wait_time()` raise `ValueError` for `cost <= 0` and for `cost > capacity`.
6. `wait_time(cost)` returns the seconds until `allow(cost)` would succeed, `0.0` if it would succeed now, and doesn't take any tokens.
7. If the clock goes backwards, no tokens are added or removed, and time is counted only once: refilling resumes once the clock passes the latest reading the bucket has seen.

The tests must pass on the current code and should fail if any of these behaviours breaks.
