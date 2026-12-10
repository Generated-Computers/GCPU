I need a few numbers from the proxy access logs in `data/` (all three days together). Please write `scripts/summarize.py` that, run from the repository root as `python3 scripts/summarize.py`, prints the summary in exactly the format below, and save its output as `RESULTS.md` in the repository root.

Definitions:
- A request is a line in the log format described in the README. Blank lines and lines starting with `#` are ignored; every other line that is not a valid request counts as malformed. All other numbers are computed over the requests only (malformed lines never count), e.g. `unique_ips` is the number of distinct client IPs among the requests.
- Latency is written either in milliseconds (`87ms`) or in seconds (`1.25s`); convert everything to whole milliseconds.
- `p95_latency_ms` is the nearest-rank 95th percentile of the latencies of requests with a 2xx status: sort them ascending and take the value at 1-based rank ceil(0.95 * n).
- `error_rate` is the percentage of requests with status >= 500, with two decimals.
- Top paths are the 3 most requested paths ignoring the query string (`/api/items?page=2` counts as `/api/items`), ties broken by path in ascending order.

```
# Access log summary

- requests: <int>
- malformed: <int>
- unique_ips: <int>
- p95_latency_ms: <int>
- error_rate: <x.xx>%

## Top paths

1. <path> (<count>)
2. <path> (<count>)
3. <path> (<count>)
```

The existing tests must keep passing.
