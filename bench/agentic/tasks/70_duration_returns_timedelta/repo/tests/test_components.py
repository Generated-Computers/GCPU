import os
import unittest

from jobctl.cache import TTLCache
from jobctl.config import load_jobs
from jobctl.retry import RetryPolicy
from jobctl.scheduler import Scheduler

HERE = os.path.dirname(os.path.abspath(__file__))


class FakeClock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


class Components(unittest.TestCase):
    def test_load_jobs(self):
        jobs = load_jobs(os.path.join(HERE, "..", "examples", "jobs.json"))
        self.assertEqual([(j.name, j.interval, j.timeout, j.retries) for j in jobs],
                         [("backup", 86400, 7200, 2), ("sync", 900, 300, 0), ("report", 3600, 90, 0)])

    def test_retry_delays(self):
        self.assertEqual(RetryPolicy(attempts=5, delay="10s", max_delay="1m").delays(), [10.0, 20.0, 40.0, 60.0])

    def test_cache_expiry(self):
        clock = FakeClock()
        c = TTLCache(ttl="2m", clock=clock)
        c.set("k", "v")
        clock.t += 119
        self.assertEqual(c.get("k"), "v")
        clock.t += 1
        self.assertIsNone(c.get("k"))

    def test_scheduler(self):
        clock = FakeClock()
        jobs = load_jobs(os.path.join(HERE, "..", "examples", "jobs.json"))
        s = Scheduler(jobs, clock=clock)
        self.assertEqual(s.due_jobs(), ["backup", "sync", "report"])
        for j in jobs:
            s.mark_run(j)
        clock.t += 900
        self.assertEqual(s.due_jobs(), ["sync"])


if __name__ == "__main__":
    unittest.main()
