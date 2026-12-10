"""Logging setup ([logging] section)."""
import json
import logging
from collections import namedtuple

from . import config

LogSettings = namedtuple("LogSettings", "level file format json")


def log_settings(cfg=None):
    cfg = cfg if cfg is not None else config.load_settings()
    sec = config.section(cfg, "logging")
    return LogSettings(
        level=sec.get("level", fallback="INFO").upper(),
        file=sec.get("file", fallback=None),
        format=sec.get("format", fallback="%(levelname)s %(message)s"),
        json=sec.getboolean("json", fallback=False),
    )


class JsonFormatter(logging.Formatter):
    def format(self, record):
        return json.dumps({"level": record.levelname, "logger": record.name, "message": record.getMessage()})


def configure(cfg=None, stream=None):
    """Configure and return the "mailer" logger. With `stream`, log there instead of the configured file."""
    s = log_settings(cfg)
    logger = logging.getLogger("mailer")
    for h in list(logger.handlers):
        logger.removeHandler(h)
    if stream is None and s.file:
        handler = logging.FileHandler(config.project_path(s.file), encoding="utf-8")
    else:
        handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter() if s.json else logging.Formatter(s.format))
    logger.addHandler(handler)
    logger.setLevel(s.level)
    logger.propagate = False
    return logger
