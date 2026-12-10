"""Environment-variable overrides."""

_TRUE = frozenset(["true", "yes", "on", "1"])
_FALSE = frozenset(["false", "no", "off", "0"])


def apply_env(config, environ, prefix="APP_"):
    """Override existing config values from `environ` in place and return `config`.

    APP_DB__HOST=x sets config["db"]["host"]: "__" separates nesting levels and names
    are lower-cased. Unknown keys are ignored; dict values cannot be replaced.
    """
    for name in sorted(environ):
        if not name.startswith(prefix):
            continue
        path = name[len(prefix):].lower().split("__")
        node = config
        for part in path[:-1]:
            node = node.get(part)
            if not isinstance(node, dict):
                break
        else:
            leaf = path[-1]
            if leaf in node and not isinstance(node[leaf], dict):
                node[leaf] = _coerce(environ[name], node[leaf])
    return config


def _coerce(text, current):
    """Convert the environment string `text` to the type of `current`."""
    if isinstance(current, bool):
        word = text.strip().lower()
        if word in _TRUE:
            return True
        if word in _FALSE:
            return False
        raise ValueError("invalid boolean value %r" % text)
    if isinstance(current, int):
        return int(text)
    if isinstance(current, float):
        return float(text)
    if isinstance(current, list):
        return [item.strip() for item in text.split(",") if item.strip()]
    return text
