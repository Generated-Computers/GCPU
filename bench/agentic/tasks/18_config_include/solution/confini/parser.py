"""Parsing config text into {section: {key: value}}."""
import re

from .errors import ConfigError

SECTION = re.compile(r"\[\s*([A-Za-z0-9_.-]+)\s*\]$")
KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*$")
INT = re.compile(r"[-+]?\d+$")
FLOAT = re.compile(r"[-+]?(\d+\.\d*|\.\d+|\d+(\.\d*)?[eE][-+]?\d+)$")
BOOLS = {"true": True, "yes": True, "on": True, "false": False, "no": False, "off": False}
ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}
INCLUDE = re.compile(r"@include\s+(.+)$")


def unquote(text, where):
    """Parse a double-quoted string (text starts with '"'); returns (value, rest after the closing quote)."""
    out, i = [], 1
    while i < len(text):
        ch = text[i]
        if ch == '"':
            return "".join(out), text[i + 1:]
        if ch == "\\":
            if i + 1 >= len(text) or text[i + 1] not in ESCAPES:
                raise ConfigError("%s: bad escape in string" % where)
            out.append(ESCAPES[text[i + 1]])
            i += 2
            continue
        out.append(ch)
        i += 1
    raise ConfigError("%s: unterminated string" % where)


def strip_comment(text):
    for marker in (" #", " ;", "\t#", "\t;"):
        i = text.find(marker)
        if i >= 0:
            text = text[:i]
    return text.strip()


def coerce(raw, where):
    if raw.startswith('"'):
        value, rest = unquote(raw, where)
        rest = rest.strip()
        if rest and rest[0] not in "#;":
            raise ConfigError("%s: text after closing quote" % where)
        return value
    raw = strip_comment(raw)
    if raw.lower() in BOOLS:
        return BOOLS[raw.lower()]
    if INT.match(raw):
        return int(raw)
    if FLOAT.match(raw):
        return float(raw)
    return raw


def parse_into(result, text, source, include=None):
    """Parse config text and merge it into the dict `result`.

    `include(path, where)` is called for '@include path' lines; without it such lines are an error."""
    section = None
    for lineno, line in enumerate(text.splitlines(), start=1):
        where = "%s:%d" % (source, lineno)
        line = line.strip()
        if not line or line[0] in "#;":
            continue
        m = INCLUDE.match(line)
        if m:
            target = m.group(1).strip()
            if target.startswith('"'):
                target, rest = unquote(target, where)
                if rest.strip():
                    raise ConfigError("%s: text after closing quote" % where)
            if include is None:
                raise ConfigError("%s: @include is only supported in files" % where)
            include(target, where)
            continue
        m = SECTION.match(line)
        if m:
            section = result.setdefault(m.group(1), {})
            continue
        if line.startswith("["):
            raise ConfigError("%s: bad section header" % where)
        key, eq, raw = line.partition("=")
        key = key.strip()
        if not eq or not KEY.match(key):
            raise ConfigError("%s: expected 'key = value'" % where)
        if section is None:
            raise ConfigError("%s: key outside of a section" % where)
        section[key] = coerce(raw.strip(), where)
    return result


def parse_string(text, source="<string>"):
    return parse_into({}, text, source)
