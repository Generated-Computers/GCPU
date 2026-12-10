# throttle

Token-bucket rate limiting for our internal APIs.

```python
from throttle import TokenBucket, rate_limited, bucket_for

bucket = bucket_for("10/s")          # 10 tokens per second, burst of 10

@rate_limited(bucket, exempt=["internal-batch"])
def handle(client_id, request):
    ...
```

`handle()` raises `throttle.RateLimited` when the bucket is empty. Calls whose first argument is in `exempt` and
health checks (`"__health__"`) are never limited.

Run the tests with `python3 -m unittest discover -s tests`.
