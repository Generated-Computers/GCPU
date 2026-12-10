"""Run history housekeeping."""
import time

from jobctl.durations import parse_duration


def prune(entries, keep="7d", now=None):
    """The entries (dicts with an epoch-seconds "ts") at most `keep` old at time `now`, oldest first."""
    if now is None:
        now = time.time()
    max_age = parse_duration(keep).total_seconds()
    return sorted((e for e in entries if now - e["ts"] <= max_age), key=lambda e: e["ts"])
