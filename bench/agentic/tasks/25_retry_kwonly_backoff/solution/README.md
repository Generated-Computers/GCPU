# fetchkit

Small helpers for talking to flaky services.

## Retrying

`fetchkit.retry.with_retry(func, attempts=3, *, delay=0.5, exceptions=(IOError,), backoff=1.0, sleep=time.sleep)`
calls `func()` until it succeeds, at most `attempts` times. Exceptions listed in
`exceptions` trigger another attempt after sleeping `delay` seconds; the delay is
multiplied by `backoff` after every failed attempt (`delay=1, backoff=2` sleeps 1, 2,
4, ... seconds). Anything else propagates immediately, and the last failure is
re-raised. Everything after `attempts` is keyword-only.

```python
from fetchkit.retry import with_retry

data = with_retry(lambda: download(url), 5, delay=1.0, exceptions=(IOError, TimeoutError), backoff=2.0)
```

## Building blocks

- `Client(transport, retries=3)` - `get(url)` retries `IOError`/`TimeoutError` with a 0.2 s delay
- `mirror_all(urls, fetch, store)` - copies every URL into a dict, 2 attempts each
- `upload(blob, send, attempts=4)` - retries the send callable with a 0.1 s delay
- `check_all(checks)` - runs health checks, 2 attempts each

```python
from fetchkit import Client

client = Client(transport=my_http_get, retries=5)
page = client.get_text("https://example.com/")
```

Every helper accepts a `sleep=` argument so tests can avoid real sleeping.

Run the tests with `python3 -m unittest discover -s tests`
