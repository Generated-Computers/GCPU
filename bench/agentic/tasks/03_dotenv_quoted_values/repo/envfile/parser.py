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
        line = _strip_comment(line)
        parts = line.split("=")
        if len(parts) < 2:
            raise EnvSyntaxError(lineno, "expected KEY=VALUE")
        key, value = parts[0].strip(), parts[1].strip()
        if not _KEY_RE.match(key):
            raise EnvSyntaxError(lineno, "invalid key %r" % key)
        result[key] = _parse_value(value, result, env, lineno)
    return result


def _strip_comment(line):
    """Drop an inline comment: a '#' preceded by whitespace."""
    m = re.search(r"\s#", line)
    if m:
        return line[:m.start()].rstrip()
    return line


def _parse_value(value, seen, env, lineno):
    if len(value) >= 2 and value[0] == value[-1] == "'":
        return value[1:-1]
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return _interpolate(_unescape(value[1:-1], lineno), seen, env)
    if value[:1] in ("'", '"'):
        raise EnvSyntaxError(lineno, "unterminated quoted value")
    return _interpolate(value, seen, env)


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
