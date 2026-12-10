import os
import subprocess
import sys
import unittest

from helpers import FIXTURE, ROOT


class MainTests(unittest.TestCase):
    def test_prints_effective_settings(self):
        env = dict(os.environ, MAILER_SETTINGS=FIXTURE)
        r = subprocess.run([sys.executable, "-m", "mailer"], cwd=ROOT, env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.splitlines(), [
            "smtp: localhost:2525 (plain, timeout 3s)",
            "queue: 3 retries, delays 1,2,4, then dead-letter",
            "templates: de,en (default de, strict)",
            "ratelimit: 5/min + 0 burst, exempt: test.local",
            "logging: WARNING",
        ])

    def test_missing_settings_file(self):
        env = dict(os.environ, MAILER_SETTINGS="/nonexistent/settings")
        r = subprocess.run([sys.executable, "-m", "mailer"], cwd=ROOT, env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True, timeout=30)
        self.assertEqual(r.returncode, 1)
        self.assertIn("cannot read settings file", r.stderr)
