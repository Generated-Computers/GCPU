"""Reading configs and filling in defaults."""
import copy
import json

DEFAULTS = {"replicas": 1, "strategy": "rolling", "debug": False, "env": {}}
HEALTHCHECK_DEFAULTS = {"path": "/health", "interval": 10, "timeout": 5}


def read_json(path):
    """The parsed JSON content of `path`, exactly as written."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def apply_defaults(config):
    """A copy of a (valid) config with the optional keys filled in."""
    cfg = copy.deepcopy(config)
    for key, value in DEFAULTS.items():
        cfg.setdefault(key, copy.deepcopy(value))
    hc = cfg.setdefault("healthcheck", {})
    for key, value in HEALTHCHECK_DEFAULTS.items():
        hc.setdefault(key, value)
    for server in cfg["servers"]:
        server.setdefault("weight", round(1.0 / len(cfg["servers"]), 3))
    return cfg


def load_config(path):
    return apply_defaults(read_json(path))
