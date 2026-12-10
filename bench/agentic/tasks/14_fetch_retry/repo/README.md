# webfetch

A tiny HTTP GET client with pluggable transports (so it can be tested without a network).

```
python3 -m webfetch URL [--timeout SECONDS] [-o FILE]
```

Prints the response body (or writes it to FILE). On failure it prints `webfetch: <error>` to stderr and exits with 1.

```python
from webfetch import Client
c = Client(transport, base_url="https://api.example.com", timeout=5)
body = c.get("/items")
```

A transport is any callable `transport(url, timeout=...)` returning a `webfetch.Response(status, body)` or raising
`OSError` (connection problems, timeouts). The client maps the outcome to:

* 2xx: the body is returned
* 5xx, 429 and `OSError`: `webfetch.TransientError`
* any other status: `webfetch.PermanentError`

Both derive from `webfetch.FetchError`.

Run the tests with `python3 -m unittest discover -s tests`.
