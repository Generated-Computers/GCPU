"""Job definitions loaded from JSON files."""
import json
from dataclasses import dataclass

from jobctl.durations import parse_duration

#: Shortest allowed interval between two runs of a job, in seconds.
MIN_INTERVAL = 60


@dataclass
class Job:
    name: str
    command: str
    interval: int  # whole seconds between two runs
    timeout: int   # whole seconds a run may take
    retries: int = 0


def job_from_dict(d):
    """Build a Job from {"name", "command", "every" (default "1h"), "timeout" (default "10m"), "retries"}."""
    interval = int(parse_duration(d.get("every", "1h")).total_seconds())
    if interval < MIN_INTERVAL:
        raise ValueError("job %r: interval must be at least %ds" % (d["name"], MIN_INTERVAL))
    timeout = int(parse_duration(d.get("timeout", "10m")).total_seconds())
    if timeout > interval:
        raise ValueError("job %r: timeout is longer than the interval" % (d["name"],))
    return Job(d["name"], d["command"], interval, timeout, int(d.get("retries", 0)))


def load_jobs(path):
    """All jobs of a JSON file {"jobs": [...]}."""
    with open(path) as f:
        data = json.load(f)
    return [job_from_dict(d) for d in data["jobs"]]
