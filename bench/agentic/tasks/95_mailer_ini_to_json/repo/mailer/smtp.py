"""SMTP connection settings ([smtp] section)."""
from collections import namedtuple

from . import config

SmtpSettings = namedtuple("SmtpSettings", "host port use_tls username password_env timeout")


def smtp_settings(cfg=None):
    """SmtpSettings from the loaded settings (loads the settings file when cfg is None)."""
    cfg = cfg if cfg is not None else config.load_settings()
    sec = config.section(cfg, "smtp")
    return SmtpSettings(
        host=sec.get("host", fallback="localhost"),
        port=sec.getint("port", fallback=25),
        use_tls=sec.getboolean("use_tls", fallback=False),
        username=sec.get("username", fallback=None),
        password_env=sec.get("password_env", fallback="MAILER_SMTP_PASSWORD"),
        timeout=sec.getfloat("timeout", fallback=30.0),
    )


def describe(cfg=None):
    """One line for `python3 -m mailer`, e.g. `smtp.example.com:587 (tls, timeout 12.5s)`."""
    s = smtp_settings(cfg)
    return "%s:%d (%s, timeout %gs)" % (s.host, s.port, "tls" if s.use_tls else "plain", s.timeout)
