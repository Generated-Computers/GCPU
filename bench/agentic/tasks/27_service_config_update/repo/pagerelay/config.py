"""Loading config/app.ini."""
import configparser

INT_KEYS = {"port", "workers", "request_timeout", "pool_size", "timeout", "dedupe_window_s",
            "escalate_after_s", "ttl_seconds"}
BOOL_KEYS = {"tls", "use_v1_api", "dedupe"}
REQUIRED_SECTIONS = ("server", "database")


class ConfigError(Exception):
    pass


def load_config(path):
    """Return {section: {key: value}} with ints and booleans converted."""
    cp = configparser.ConfigParser()
    if not cp.read(path):
        raise ConfigError("cannot read %s" % path)
    for section in REQUIRED_SECTIONS:
        if not cp.has_section(section):
            raise ConfigError("missing [%s] section" % section)
    out = {}
    for section in cp.sections():
        values = {}
        for key in cp[section]:
            if key in INT_KEYS:
                values[key] = cp.getint(section, key)
            elif key in BOOL_KEYS:
                values[key] = cp.getboolean(section, key)
            else:
                values[key] = cp.get(section, key)
        out[section] = values
    return out
