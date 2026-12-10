# edge-logs

Access logs of the shop's edge proxy for 2024-06-01 .. 2024-06-03, one file per day in `data/`, plus a small parser
in `tools/logparse.py`.

Log format (one request per line, single spaces):

```
2024-06-01T00:00:07Z 10.0.3.17 GET /api/items?page=2 200 87ms 1532
timestamp            client    method path         status latency bytes
```

* Blank lines and lines starting with `#` are annotations written by the proxy, not requests.
* The proxy occasionally writes broken lines (truncated writes, missing fields); they are not requests either.
* Since the proxy upgrade on 2024-06-02, latencies of one second or more are written in seconds (`1.25s`) instead of
  milliseconds (`1250ms`). `tools/logparse.py` predates the upgrade.

Run the tests with `python3 -m unittest discover -s tests`.
