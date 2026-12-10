import unittest

from helpers import load_fixture
from mailer import queue


class QueueTests(unittest.TestCase):
    def test_policy(self):
        p = queue.queue_policy(load_fixture())
        self.assertEqual(p, queue.QueuePolicy("/tmp/mailer-test-queue", 3, [1, 2, 4], True))

    def test_next_delay(self):
        cfg = load_fixture()
        self.assertEqual([queue.next_delay(a, cfg) for a in (1, 2, 3, 4)], [1, 2, 4, None])

    def test_last_delay_repeats(self):
        cfg = load_fixture()
        cfg["queue"]["max_retries"] = "5"
        self.assertEqual([queue.next_delay(a, cfg) for a in (3, 4, 5, 6)], [4, 4, 4, None])

    def test_defaults(self):
        cfg = load_fixture()
        for key in ("retry_delays", "max_retries", "dead_letter"):
            cfg.remove_option("queue", key)
        p = queue.queue_policy(cfg)
        self.assertEqual((p.max_retries, p.retry_delays, p.dead_letter), (3, [60], True))
        self.assertEqual(queue.give_up_action(cfg), "dead-letter")
