"""Loading the mailer settings file (INI, read with configparser)."""
import configparser
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV_VAR = "MAILER_SETTINGS"
DEFAULT_FILE = os.path.join(ROOT, "settings.ini")


class ConfigError(Exception):
    pass


def settings_path(path=None):
    """The settings file: the explicit path, else $MAILER_SETTINGS, else settings.ini in the project root."""
    return path or os.environ.get(ENV_VAR) or DEFAULT_FILE


def load_settings(path=None):
    """Read the settings file and return the ConfigParser; ConfigError if it cannot be read."""
    p = settings_path(path)
    cp = configparser.ConfigParser()
    if not cp.read(p, encoding="utf-8"):
        raise ConfigError("cannot read settings file %s" % p)
    return cp


def section(cfg, name):
    """The [name] section of the loaded settings; a missing section is a ConfigError."""
    if not cfg.has_section(name):
        raise ConfigError("missing section [%s]" % name)
    return cfg[name]


def project_path(p):
    """Paths in the settings are relative to the project root unless they are absolute."""
    return p if os.path.isabs(p) else os.path.join(ROOT, p)
