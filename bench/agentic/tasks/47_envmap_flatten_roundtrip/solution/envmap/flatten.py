"""config dict -> environment variables."""
from .keys import check_key, make_name
from .values import encode_value


def flatten(config, prefix="APP"):
    """Flatten `config` (a dict) into {variable name: string value} (see README.md, "Encoding")."""
    if not isinstance(config, dict):
        raise TypeError("config must be a dict, not %s" % type(config).__name__)
    check_key(prefix)
    out = {}
    _walk(config, [prefix], out)
    return out


def _walk(value, path, out):
    if isinstance(value, (dict, list)) and not value and len(path) > 1:
        out[make_name(path)] = encode_value(value)    # empty container below the top level: '{}' / '[]'
    elif isinstance(value, dict):
        for key, item in value.items():
            _walk(item, path + [check_key(key)], out)
    elif isinstance(value, list):
        for i, item in enumerate(value):
            _walk(item, path + [str(i)], out)
    else:
        out[make_name(path)] = encode_value(value)
