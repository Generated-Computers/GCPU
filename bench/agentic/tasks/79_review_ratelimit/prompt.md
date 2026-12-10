I got these review comments on my `throttle` PR. Please address all five:

1. `throttle/bucket.py`: `time.time()` jumps when the wall clock is adjusted (NTP corrections), and the bucket then
   refills wrongly. Use `time.monotonic()` by default and let callers inject the clock, so tests don't have to
   sleep: `TokenBucket(rate, capacity, clock=None)`, where `clock` is a zero-argument callable that returns seconds
   as a float. When `clock` is None, use `time.monotonic`.
2. `throttle/bucket.py`: `TokenBucket` accepts nonsense such as `rate=0` or `capacity=0`. Raise `ValueError` unless
   `rate > 0` and `capacity >= 1`.
3. `throttle/parse.py`: `parse_rate` only understands per-second rates. Please also accept per-minute and per-hour
   rates. The accepted unit spellings after the slash are `s`, `sec`, `second`, `m`, `min`, `minute`, `h` and
   `hour`, case-insensitive, with optional spaces around the number, the slash and the unit. The result is still
   tokens per second as a float, so `"30/min"` gives 0.5. Anything else should raise `ValueError` with a message that
   includes the text that was passed in, not just "bad rate".
4. `throttle/decorators.py`: `exempt=[]` is a mutable default argument, and `rate_limited` appends `"__health__"`
   to it, and also to the caller's own list. Make the default `None`, never modify what the caller passes in, and
   keep health checks exempt.
5. `throttle/decorators.py`: library code shouldn't `print()`. Log through `logging.getLogger("throttle")` at
   WARNING level with the message `rate limit exceeded for <function name>` (e.g. `rate limit exceeded for handle`),
   and don't print anything.

The existing tests must keep passing.
