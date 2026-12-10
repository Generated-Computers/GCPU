"""Username normalization rules (see README.md, section Usernames)."""
import unicodedata

from .errors import InvalidUsername

MAX_LEN = 32


def canonical(name):
    """Canonical key of a username: two usernames are the same account iff their keys are equal."""
    return unicodedata.normalize("NFKC", name.strip()).casefold()


def check_username(name):
    """Return the display form of `name` (stripped) or raise InvalidUsername."""
    display = name.strip()
    if not display:
        raise InvalidUsername("username must not be empty")
    if len(display) > MAX_LEN:
        raise InvalidUsername("username is longer than %d characters" % MAX_LEN)
    for ch in display:
        if ch.isspace() or not ch.isprintable():
            raise InvalidUsername("username must not contain whitespace or control characters")
    return display
