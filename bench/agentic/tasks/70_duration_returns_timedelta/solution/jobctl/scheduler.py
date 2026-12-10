"""Decides which jobs are due."""
import time

from jobctl.durations import parse_duration


class Scheduler:
    """Tracks the last run of each job. `grace`: a job counts as due this long before its next run time."""

    def __init__(self, jobs, clock=time.time, grace="0s"):
        self.jobs = list(jobs)
        self.clock = clock
        self.grace = parse_duration(grace).total_seconds()
        self.last_run = {}

    def next_run(self, job):
        """Epoch seconds of the job's next run (now if it never ran)."""
        last = self.last_run.get(job.name)
        if last is None:
            return self.clock()
        return last + job.interval

    def due_jobs(self):
        """Names of the jobs that are due now, in definition order."""
        now = self.clock()
        return [j.name for j in self.jobs if self.next_run(j) - self.grace <= now]

    def mark_run(self, job, when=None):
        self.last_run[job.name] = self.clock() if when is None else when
