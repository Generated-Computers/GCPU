import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mailer import config  # noqa: E402

FIXTURE = os.path.join(HERE, "fixtures", "test_settings.ini")


def load_fixture():
    """A fresh copy of the test settings (tests may modify it)."""
    return config.load_settings(FIXTURE)
