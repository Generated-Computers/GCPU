"""Load layered JSON configs. The rules are described in README.md ("How configs are loaded")."""
import json
import os

from .env import apply_env_overrides
from .errors import ConfigError
from .merge import deep_merge

# parsed files, keyed by absolute path (configs are read a lot by the workers)
_CACHE = {}


def _read_json(path):
    """Parse one JSON file and check that it holds an object.

    The parsed dict is cached and shared: callers must never modify it (deep_merge builds new dicts).
    """
    key = os.path.abspath(path)
    if key not in _CACHE:
        try:
            with open(key, encoding="utf-8") as f:
                data = json.load(f)
        except OSError as e:
            raise ConfigError("cannot read %s: %s" % (path, e.strerror))
        except ValueError as e:
            raise ConfigError("invalid JSON in %s: %s" % (path, e))
        if not isinstance(data, dict):
            raise ConfigError("%s: the top-level value must be an object" % path)
        _CACHE[key] = data
    return _CACHE[key]


def _extends_list(data, path):
    ext = data.get("extends", [])
    if isinstance(ext, str):
        ext = [ext]
    if not isinstance(ext, list) or not all(isinstance(x, str) for x in ext):
        raise ConfigError("%s: 'extends' must be a string or a list of strings" % path)
    return ext


def _load_file(path, stack):
    """Load one file with everything it extends, without environment overrides.

    `stack` lists the absolute paths of the files currently being loaded (outermost first), to detect cycles.
    """
    path = os.path.abspath(path)
    if path in stack:
        chain = [os.path.basename(p) for p in stack] + [os.path.basename(path)]
        raise ConfigError("extends cycle: " + " -> ".join(chain))
    data = _read_json(path)
    stack = stack + [path]
    here = os.path.dirname(path)
    merged = {}
    for ref in _extends_list(data, path):
        merged = deep_merge(merged, _load_file(os.path.join(here, ref), stack))
    own = {k: v for k, v in data.items() if k != "extends"}
    return deep_merge(merged, own)


def load_config(path, env=None):
    """Load the config file at `path` (with its `extends` chain) and apply environment overrides.

    `env` is a mapping of environment variables; it defaults to os.environ. Raises ConfigError.
    """
    config = _load_file(path, [])
    return apply_env_overrides(config, os.environ if env is None else env)
