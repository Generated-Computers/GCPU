"""Sleeping between attempts."""
import time

from jobctl.durations import parse_duration


def wait_before_retry(attempt, base="2s", cap="1m", sleep=time.sleep):
    """Sleep base * 2**attempt, but at most cap. Returns the number of seconds slept (int)."""
    seconds = int(min(parse_duration(base) * 2 ** attempt, parse_duration(cap)).total_seconds())
    sleep(seconds)
    return seconds
