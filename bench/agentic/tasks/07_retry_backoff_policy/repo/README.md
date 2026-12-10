# retrying

Retry a callable with exponential backoff (stdlib only).

```python
from retrying import Backoff, RetryPolicy, call_with_retry, retry

policy = RetryPolicy(max_attempts=5, backoff=Backoff(base=0.5, factor=2.0, max_delay=30.0),
                     retry_on=(ConnectionError, TimeoutError))
data = call_with_retry(fetch, policy, args=("https://example.com",))

@retry(max_attempts=3, retry_on=ConnectionError)
def ping(host): ...
```

- `Backoff(base, factor, max_delay)`: the delay before retry number n (n = 1, 2, ...) is
  `base * factor ** (n - 1)`, capped at `max_delay`. `delays(k)` lists the first k delays.
- `RetryPolicy(max_attempts, backoff, retry_on)`: `max_attempts` is the total number of calls (1 = no retry).
  `retry_on` is an exception class or a tuple/list of classes; other exceptions propagate immediately.
- `call_with_retry(fn, policy=None, sleep=time.sleep, on_retry=None, args=(), kwargs=None)` returns the first
  successful result. Before each retry it calls `on_retry(retry_number, exception, delay)` and then
  `sleep(delay)`. When every attempt failed it raises `RetryError` (`.attempts`, `.last_exception`, chained to
  the last exception).
- `@retry(max_attempts=3, retry_on=Exception, base=0.5, factor=2.0, max_delay=30.0, sleep=None, on_retry=None)`
  wraps a function with `call_with_retry`.

Run the tests with `python3 -m unittest discover -s tests`
