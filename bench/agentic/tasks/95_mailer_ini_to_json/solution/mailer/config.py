"""Loading the mailer settings file (JSON: one object per section)."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV_VAR = "MAILER_SETTINGS"
DEFAULT_FILE = os.path.join(ROOT, "config.json")


class ConfigError(Exception):
    pass


def settings_path(path=None):
    """The settings file: the explicit path, else $MAILER_SETTINGS, else config.json in the project root."""
    return path or os.environ.get(ENV_VAR) or DEFAULT_FILE


def load_config(path=None):
    """Read the settings file and return it as a dict; ConfigError if it cannot be read or parsed."""
    p = settings_path(path)
    try:
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        raise ConfigError("cannot read settings file %s: %s" % (p, e))
    if not isinstance(data, dict):
        raise ConfigError("settings file %s must contain a JSON object" % p)
    return data


def section(cfg, name):
    """The `name` section of the loaded settings; a missing section is a ConfigError."""
    sec = cfg.get(name)
    if not isinstance(sec, dict):
        raise ConfigError("missing section [%s]" % name)
    return sec


def project_path(p):
    """Paths in the settings are relative to the project root unless they are absolute."""
    return p if os.path.isabs(p) else os.path.join(ROOT, p)
