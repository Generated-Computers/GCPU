"""Environment variable overrides (SVC__SECTION__KEY=value)."""
from .errors import ConfigError

PREFIX = "SVC__"


def _coerce(raw, current, name):
    """Convert the string `raw` to the type of `current` (the value it replaces)."""
    if current is None:
        return raw
    if isinstance(current, (dict, list)):
        raise ConfigError("%s: cannot override a %s with a single value" % (name, type(current).__name__))
    try:
        return type(current)(raw)
    except ValueError:
        raise ConfigError("%s: cannot convert %r to %s" % (name, raw, type(current).__name__))


def apply_env_overrides(config, env):
    """Apply every SVC__... variable in `env` to `config` (in place) and return it."""
    for name in sorted(env):
        if not name.upper().startswith(PREFIX):
            continue
        path = [part.lower() for part in name[len(PREFIX):].split("__")]
        node = config
        for part in path[:-1]:
            child = node.get(part)
            if child is None:
                child = node[part] = {}
            elif not isinstance(child, dict):
                raise ConfigError("%s: %r is not a section" % (name, part))
            node = child
        node[path[-1]] = _coerce(env[name], node.get(path[-1]), name)
    return config
