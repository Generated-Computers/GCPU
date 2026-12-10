Our webfetch client gives up on the first hiccup. Please add retries with exponential backoff:

- `Client(transport, base_url="", timeout=10.0, retries=0, backoff=0.5, sleep=time.sleep)`. When an attempt fails with `TransientError`, the request is repeated up to `retries` more times; before the k-th retry (k = 1, 2, ...) the client calls `sleep(backoff * 2 ** (k - 1))` (so 0.5, 1.0, 2.0, ... by default) and never sleeps otherwise. A `PermanentError` is raised immediately without retrying. When all attempts fail, the last `TransientError` is raised. A negative `retries` raises `ValueError("retries must be >= 0")` and a negative `backoff` raises `ValueError("backoff must be >= 0")`.
- The CLI gets `--retries N` (default 0) and `--backoff SECONDS` (default 0.5), passed to the client; the output and error handling stay as they are.

Please document both flags in the README.
