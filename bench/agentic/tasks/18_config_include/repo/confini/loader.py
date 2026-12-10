"""Loading config files."""
from .errors import ConfigError
from .parser import parse_into


def read_text(path):
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        raise ConfigError("%s: file not found" % path) from None


def load(path):
    """Parse the config file at path into {section: {key: value}}."""
    return parse_into({}, read_text(path), path)
