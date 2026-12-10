"""Variable names: PREFIX__seg1__seg2..."""
import re

SEP = "__"
KEY_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*(_[A-Za-z0-9]+)*\Z")


def check_key(key):
    """Return `key` if it is a valid dict key / prefix (see README), else raise ValueError."""
    if not isinstance(key, str) or not KEY_RE.match(key):
        raise ValueError("invalid key %r" % (key,))
    return key


def make_name(segments):
    """['APP', 'db', 'host'] -> 'APP__db__host'."""
    return SEP.join(segments)


def split_name(name):
    """'APP__db__host' -> ['APP', 'db', 'host']."""
    return name.split(SEP)
