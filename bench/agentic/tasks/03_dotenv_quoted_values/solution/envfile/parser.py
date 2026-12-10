"""Parser for .env files (see README for the format)."""
import re

from .errors import EnvSyntaxError

_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_ESCAPES = {"n": "\n", "t": "\t", '"': '"', "\\": "\\"}


def parse(text, environ=None):
    """Parse .env text into a dict of str -> str."""
    result = {}
    env = environ if environ is not None else {}
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, sep, value = line.partition("=")
        if not sep:
            raise EnvSyntaxError(lineno, "expected KEY=VALUE")
        key = key.strip()
        if not _KEY_RE.match(key):
            raise EnvSyntaxError(lineno, "invalid key %r" % key)
        result[key] = _parse_value(value, result, env, lineno)
    return result


def _strip_comment(value):
    """Drop an inline comment: a '#' preceded by whitespace."""
    m = re.search(r"\s#", value)
    if m:
        return value[:m.start()]
    return value


def _closing_double_quote(value):
    i = 1
    while i < len(value):
        if value[i] == "\\":
            i += 2
            continue
        if value[i] == '"':
            return i
        i += 1
    return -1


def _check_rest(rest, lineno):
    rest = rest.strip()
    if rest and not rest.startswith("#"):
        raise EnvSyntaxError(lineno, "unexpected text after quoted value")


def _parse_value(value, seen, env, lineno):
    stripped = value.strip()
    if stripped[:1] == "'":
        end = stripped.find("'", 1)
        if end < 0:
            raise EnvSyntaxError(lineno, "unterminated quoted value")
        _check_rest(stripped[end + 1:], lineno)
        return stripped[1:end]
    if stripped[:1] == '"':
        end = _closing_double_quote(stripped)
        if end < 0:
            raise EnvSyntaxError(lineno, "unterminated quoted value")
        _check_rest(stripped[end + 1:], lineno)
        return _interpolate(_unescape(stripped[1:end], lineno), seen, env)
    return _interpolate(_strip_comment(value).strip(), seen, env)


def _unescape(body, lineno):
    out = []
    i = 0
    while i < len(body):
        ch = body[i]
        if ch == "\\":
            if i + 1 >= len(body):
                raise EnvSyntaxError(lineno, "dangling backslash")
            nxt = body[i + 1]
            out.append(_ESCAPES.get(nxt, "\\" + nxt))
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _interpolate(value, seen, env):
    def repl(m):
        name = m.group(1)
        if name in seen:
            return seen[name]
        return env.get(name, "")
    return _VAR_RE.sub(repl, value)
