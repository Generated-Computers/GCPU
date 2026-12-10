"""Load a profile: DEFAULTS <- profile chain (via "extends") <- environment."""
import json
import os

from .defaults import DEFAULTS
from .env import apply_env
from .merge import deep_merge


class ConfigError(Exception):
    pass


def _read_profile(profile, config_dir):
    path = os.path.join(config_dir, profile + ".json")
    if not os.path.exists(path):
        raise ConfigError("unknown profile %r (no %s)" % (profile, path))
    with open(path) as fh:
        try:
            data = json.load(fh)
        except ValueError as e:
            raise ConfigError("%s: %s" % (path, e))
    if not isinstance(data, dict):
        raise ConfigError("%s: top level must be an object" % path)
    return data


def _profile_chain(profile, config_dir, seen=()):
    """Merged overrides of `profile` and the profiles it extends (parents first)."""
    if profile in seen:
        raise ConfigError("profile inheritance loop: %s" % " -> ".join(seen + (profile,)))
    data = _read_profile(profile, config_dir)
    parent = data.pop("extends", None)
    if parent is None:
        return data
    return deep_merge(_profile_chain(parent, config_dir, seen + (profile,)), data)


def load_config(profile, config_dir, environ=None, prefix="APP_"):
    """Return the configuration for `profile`."""
    cfg = deep_merge(DEFAULTS, _profile_chain(profile, config_dir))
    if environ is not None:
        apply_env(cfg, environ, prefix)
    return cfg
