""".env files: NAME=value lines."""


def dumps(env):
    """{name: value} -> .env text, one NAME=value line per variable, sorted by name."""
    lines = []
    for name in sorted(env):
        value = env[name]
        if "\n" in value or "\r" in value:
            raise ValueError("%s: value contains a newline" % name)
        lines.append("%s=%s\n" % (name, value))
    return "".join(lines)


def loads(text):
    """.env text -> {name: value}. Blank lines and '#' comment lines are skipped."""
    env = {}
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        name, sep, value = line.partition("=")
        if not sep or not name.strip():
            raise ValueError("line %d: expected NAME=value" % lineno)
        env[name.strip()] = value
    return env
