"""Per-recipient rate limiting ([ratelimit] section)."""
from . import config


class RateLimiter:
    def __init__(self, per_minute, burst, exempt_domains):
        self.per_minute = per_minute
        self.burst = burst
        self.exempt_domains = exempt_domains

    @classmethod
    def from_config(cls, cfg=None):
        cfg = cfg if cfg is not None else config.load_config()
        sec = config.section(cfg, "ratelimit")
        exempt = [d.strip().lower() for d in sec.get("exempt_domains", [])]
        return cls(int(sec.get("per_minute", 60)), int(sec.get("burst", 10)), exempt)

    def is_exempt(self, address):
        return address.rsplit("@", 1)[-1].lower() in self.exempt_domains

    def allow(self, address, sent_last_minute):
        """May one more message go to `address`, given how many it got in the last minute?"""
        return self.is_exempt(address) or sent_last_minute < self.per_minute + self.burst
