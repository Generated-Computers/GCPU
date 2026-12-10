"""python3 -m mailer: print the effective settings, as a sanity check after editing them."""
import sys

from . import config, logsetup, queue, ratelimit, smtp, templates


def main():
    try:
        cfg = config.load_settings()
    except config.ConfigError as e:
        print("mailer: %s" % e, file=sys.stderr)
        return 1
    p = queue.queue_policy(cfg)
    t = templates.template_settings(cfg)
    r = ratelimit.RateLimiter.from_config(cfg)
    lg = logsetup.log_settings(cfg)
    print("smtp: " + smtp.describe(cfg))
    print("queue: %d retries, delays %s, then %s" % (p.max_retries, ",".join(map(str, p.retry_delays)),
                                                     queue.give_up_action(cfg)))
    print("templates: %s (default %s%s)" % (",".join(t.locales), t.default_locale, ", strict" if t.strict else ""))
    print("ratelimit: %d/min + %d burst, exempt: %s" % (r.per_minute, r.burst, ",".join(r.exempt_domains) or "-"))
    print("logging: %s%s" % (lg.level, " (json)" if lg.json else ""))
    return 0


sys.exit(main())
