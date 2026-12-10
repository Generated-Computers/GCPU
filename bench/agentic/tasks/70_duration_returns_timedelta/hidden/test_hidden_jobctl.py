import os
import subprocess
import sys
import unittest
from datetime import timedelta

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class FakeClock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


class NewContract(unittest.TestCase):
    def test_parse_returns_timedelta(self):
        from jobctl.durations import parse_duration
        import jobctl
        cases = {"45s": timedelta(seconds=45), "5m": timedelta(minutes=5), "1h30m": timedelta(hours=1, minutes=30),
                 "2d 4h": timedelta(days=2, hours=4), " 90 ": timedelta(seconds=90), "0s": timedelta(0),
                 "1H": timedelta(hours=1)}
        for text, want in cases.items():
            got = parse_duration(text)
            self.assertIsInstance(got, timedelta, text)
            self.assertEqual(got, want, text)
        self.assertEqual(jobctl.parse_duration("3m"), timedelta(minutes=3))
        for bad in ["", "5x", "1h1h", "1.5h", "-5s", "1h junk"]:
            with self.assertRaises(ValueError, msg=bad):
                parse_duration(bad)

    def test_format_takes_timedelta(self):
        from jobctl.durations import format_duration
        self.assertEqual(format_duration(timedelta(hours=1, minutes=30)), "1h30m")
        self.assertEqual(format_duration(timedelta(0)), "0s")
        self.assertEqual(format_duration(timedelta(days=1, seconds=3661)), "1d1h1m1s")
        self.assertEqual(format_duration(timedelta(seconds=90.7)), "1m30s")
        self.assertEqual(format_duration(timedelta(milliseconds=500)), "0s")
        for bad in [5400, 90.0, "5m"]:
            with self.assertRaises(TypeError, msg=repr(bad)):
                format_duration(bad)
        with self.assertRaises(ValueError):
            format_duration(timedelta(seconds=-1))


class ConfigModule(unittest.TestCase):
    def test_jobs(self):
        from jobctl.config import job_from_dict, load_jobs
        j = job_from_dict({"name": "a", "command": "x", "every": "2m", "timeout": "2m", "retries": "3"})
        self.assertEqual((j.interval, j.timeout, j.retries), (120, 120, 3))
        self.assertIsInstance(j.interval, int)
        self.assertIsInstance(j.timeout, int)
        d = job_from_dict({"name": "d", "command": "x"})
        self.assertEqual((d.interval, d.timeout), (3600, 600))
        self.assertEqual(job_from_dict({"name": "m", "command": "x", "every": "60", "timeout": "1s"}).interval, 60)
        with self.assertRaises(ValueError):
            job_from_dict({"name": "b", "command": "x", "every": "59s"})
        with self.assertRaises(ValueError):
            job_from_dict({"name": "c", "command": "x", "every": "2m", "timeout": "2m1s"})
        jobs = load_jobs(os.path.join(WS, "examples", "jobs.json"))
        self.assertEqual([(j.interval, j.timeout) for j in jobs], [(86400, 7200), (900, 300), (3600, 90)])


class SchedulerModule(unittest.TestCase):
    def test_grace(self):
        from jobctl.config import job_from_dict
        from jobctl.scheduler import Scheduler
        clock = FakeClock(1000.0)
        job = job_from_dict({"name": "s", "command": "x", "every": "15m", "timeout": "1m"})
        s = Scheduler([job], clock=clock, grace="30s")
        self.assertEqual(s.due_jobs(), ["s"])
        s.mark_run(job)
        self.assertEqual(s.next_run(job), 1900.0)
        clock.t = 1869.0
        self.assertEqual(s.due_jobs(), [])
        clock.t = 1870.0
        self.assertEqual(s.due_jobs(), ["s"])
        s2 = Scheduler([job], clock=clock)
        s2.mark_run(job, when=1000.0)
        self.assertEqual(s2.due_jobs(), [])
        clock.t = 1900.0
        self.assertEqual(s2.due_jobs(), ["s"])


class RetryModule(unittest.TestCase):
    def test_delays(self):
        from jobctl.retry import RetryPolicy
        d = RetryPolicy(attempts=4, delay="1m", max_delay="150s").delays()
        self.assertEqual(d, [60.0, 120.0, 150.0])
        self.assertTrue(all(type(x) is float for x in d), d)
        self.assertEqual(RetryPolicy().delays(), [1.0, 2.0])
        self.assertEqual(RetryPolicy(attempts=1).delays(), [])


class TimeoutModule(unittest.TestCase):
    def test_deadline(self):
        from jobctl.timeout import Deadline
        clock = FakeClock(50.0)
        d = Deadline("2m", clock=clock)
        self.assertEqual(d.remaining(), 120.0)
        clock.t += 30.5
        self.assertEqual(d.remaining(), 89.5)
        self.assertFalse(d.expired())
        clock.t += 200
        self.assertEqual(d.remaining(), 0.0)
        self.assertTrue(d.expired())


class CacheModule(unittest.TestCase):
    def test_ttl(self):
        from jobctl.cache import TTLCache
        clock = FakeClock()
        c = TTLCache(ttl="90s", clock=clock)
        c.set("a", 1)
        clock.t += 45
        c.set("b", 2)
        self.assertEqual(len(c), 2)
        clock.t += 44.9
        self.assertEqual(c.get("a"), 1)
        clock.t += 0.1
        self.assertIsNone(c.get("a"))
        self.assertEqual(c.get("b"), 2)
        self.assertEqual(len(c), 1)


class LimitsModule(unittest.TestCase):
    def test_window(self):
        from jobctl.limits import RateWindow
        clock = FakeClock(0.0)
        w = RateWindow(2, window="10s", clock=clock)
        self.assertTrue(w.allow())
        clock.t = 1.0
        self.assertTrue(w.allow())
        clock.t = 2.0
        self.assertFalse(w.allow())
        clock.t = 10.0
        self.assertTrue(w.allow())
        clock.t = 10.5
        self.assertFalse(w.allow())
        clock.t = 11.0
        self.assertTrue(w.allow())
        clock.t = 11.5
        self.assertFalse(w.allow())
        clock.t = 20.5
        self.assertTrue(w.allow())


class BackoffModule(unittest.TestCase):
    def test_wait(self):
        from jobctl.backoff import wait_before_retry
        slept = []
        got = [wait_before_retry(a, base="3s", cap="20s", sleep=slept.append) for a in range(4)]
        self.assertEqual(got, [3, 6, 12, 20])
        self.assertTrue(all(type(x) is int for x in got), got)
        self.assertEqual(slept, [3, 6, 12, 20])
        self.assertTrue(all(isinstance(x, (int, float)) for x in slept), slept)
        self.assertEqual(wait_before_retry(10, sleep=slept.append), 60)


class HistoryModule(unittest.TestCase):
    def test_prune(self):
        from jobctl.history import prune
        entries = [{"ts": 10000 - 3601, "id": 1}, {"ts": 9000, "id": 2}, {"ts": 10000 - 3600, "id": 3},
                   {"ts": 9999.5, "id": 4}]
        self.assertEqual([e["id"] for e in prune(entries, keep="1h", now=10000)], [3, 2, 4])
        self.assertEqual([e["id"] for e in prune(entries, keep="10m", now=10000.0)], [4])


class HeartbeatModule(unittest.TestCase):
    def test_stale(self):
        from jobctl.heartbeat import is_stale, stale_workers
        self.assertFalse(is_stale(1000, 1090))
        self.assertTrue(is_stale(1000, 1090.5))
        self.assertTrue(is_stale(1000, 1061, max_age="1m"))
        beats = {"w3": 500.0, "w1": 920.0, "w2": 980.0}
        self.assertEqual(stale_workers(beats, 1000.0, max_age="1m"), ["w1", "w3"])
        self.assertEqual(stale_workers(beats, 1000.0), ["w3"])


class ReportModule(unittest.TestCase):
    def test_summary(self):
        from jobctl.report import run_summary
        runs = [("b", 10.4), ("a", 3599.6), ("b", 50.2), ("a", 0.4), ("c", 90061.0)]
        self.assertEqual(run_summary(runs), "a: 2 runs, total 1h, longest 1h\n"
                                            "b: 2 runs, total 1m1s, longest 50s\n"
                                            "c: 1 runs, total 1d1h1m1s, longest 1d1h1m1s")
        self.assertEqual(run_summary([]), "")


class Cli(unittest.TestCase):
    def cli(self, *args):
        env = dict(os.environ, PYTHONPATH=WS)
        p = subprocess.run([sys.executable, "-m", "jobctl"] + list(args), cwd=WS, env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True, timeout=30)
        return p.returncode, p.stdout, p.stderr

    def test_commands(self):
        self.assertEqual(self.cli("parse", "2d 4h"), (0, "187200\n", ""))
        self.assertEqual(self.cli("parse", "90"), (0, "90\n", ""))
        self.assertEqual(self.cli("fmt", "90061"), (0, "1d1h1m1s\n", ""))
        self.assertEqual(self.cli("fmt", "0"), (0, "0s\n", ""))
        self.assertEqual(self.cli("check", "examples/jobs.json"),
                         (0, "backup: every 1d, timeout 2h, retries 2\nsync: every 15m, timeout 5m, retries 0\n"
                             "report: every 1h, timeout 1m30s, retries 0\n", ""))
        self.assertEqual(self.cli("parse", "soon"), (1, "", "jobctl: invalid duration: 'soon'\n"))


if __name__ == "__main__":
    unittest.main()
