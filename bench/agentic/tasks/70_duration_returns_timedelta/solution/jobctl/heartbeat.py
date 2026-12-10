"""Worker heartbeats."""
from jobctl.durations import parse_duration


def is_stale(last_beat, now, max_age="90s"):
    """True if the heartbeat at epoch seconds `last_beat` is more than max_age old at `now`."""
    return now - last_beat > parse_duration(max_age).total_seconds()


def stale_workers(beats, now, max_age="90s"):
    """Sorted names of the workers in {name: last heartbeat} whose heartbeat is stale."""
    return sorted(name for name, t in beats.items() if is_stale(t, now, max_age))
