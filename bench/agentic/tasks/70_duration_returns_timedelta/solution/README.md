# jobctl

Small building blocks for running periodic jobs: job files, a scheduler, retry/backoff policies, deadlines,
a TTL cache, a sliding-window rate limit, run history pruning and worker heartbeats.

## Durations

Everything that takes a time span accepts a human-friendly duration string: `"45s"`, `"5m"`, `"1h30m"`,
`"2d 4h"` (units `d`, `h`, `m`, `s`, each at most once) or a bare number of seconds (`"90"`).

```python
from datetime import timedelta
from jobctl import parse_duration, format_duration

parse_duration("1h30m")                        # -> datetime.timedelta(seconds=5400)
format_duration(timedelta(hours=1, minutes=30))  # -> "1h30m"
```

## Job files

```json
{"jobs": [{"name": "sync", "command": "rsync -a src/ dst/", "every": "15m", "timeout": "5m", "retries": 1}]}
```

`every` defaults to `1h` (minimum 60 seconds), `timeout` to `10m` (at most the interval).

## Command line

```
python -m jobctl parse 1h30m          # 5400
python -m jobctl fmt 5400             # 1h30m
python -m jobctl check examples/jobs.json
```

## Tests

```
python -m unittest discover -s tests
```
