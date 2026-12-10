"""File-level helpers around parser.parse."""
import io

from .parser import parse


def load(path, environ=None, encoding="utf-8"):
    """Parse the .env file at `path`; `${VAR}` falls back to `environ` for keys not defined in the file."""
    with io.open(path, encoding=encoding) as fh:
        return parse(fh.read(), environ)


def load_into_environ(path, environ, override=False):
    """Load `path` and copy its keys into the `environ` mapping (existing keys are kept unless override)."""
    values = load(path, environ)
    for key, value in values.items():
        if override or key not in environ:
            environ[key] = value
    return values
