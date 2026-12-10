"""Loading config files (with @include support)."""
import os

from .errors import ConfigError
from .parser import parse_into


def read_text(path):
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        raise ConfigError("%s: file not found" % path) from None


def _load_into(result, path, chain):
    """Parse the file at path into result; chain = [(realpath, basename)] of the files including it."""
    real = os.path.realpath(path)
    chain = chain + [(real, os.path.basename(path))]
    if real in [r for r, _ in chain[:-1]]:
        raise ConfigError("include cycle: " + " -> ".join(name for _, name in chain))

    def include(target, where):
        full = os.path.join(os.path.dirname(path), target)
        if not os.path.isfile(full):
            raise ConfigError("%s: cannot include '%s': file not found" % (where, target))
        _load_into(result, full, chain)

    return parse_into(result, read_text(path), path, include)


def load(path):
    """Parse the config file at path into {section: {key: value}}, following @include directives."""
    return _load_into({}, path, [])
