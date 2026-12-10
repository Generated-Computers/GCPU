"""Outgoing queue and retry policy ([queue] section)."""
from collections import namedtuple

from . import config

QueuePolicy = namedtuple("QueuePolicy", "directory max_retries retry_delays dead_letter")


def queue_policy(cfg=None):
    cfg = cfg if cfg is not None else config.load_settings()
    sec = config.section(cfg, "queue")
    delays = [int(x) for x in sec.get("retry_delays", fallback="60").split(",") if x.strip()]
    return QueuePolicy(
        directory=config.project_path(sec.get("directory", fallback="var/queue")),
        max_retries=sec.getint("max_retries", fallback=3),
        retry_delays=delays,
        dead_letter=sec.getboolean("dead_letter", fallback=True),
    )


def next_delay(attempt, cfg=None):
    """Seconds to wait before retry number `attempt` (1-based); the last delay repeats. None means give up:
    the message goes to the dead-letter folder (or is dropped when dead_letter is off)."""
    p = queue_policy(cfg)
    if attempt > p.max_retries:
        return None
    return p.retry_delays[min(attempt, len(p.retry_delays)) - 1]


def give_up_action(cfg=None):
    return "dead-letter" if queue_policy(cfg).dead_letter else "drop"
