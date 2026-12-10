"""URL slugs for post titles."""
import re
import unicodedata

DEFAULT_MAX_LENGTH = 50
FALLBACK = "untitled"


def slugify(text, max_length=DEFAULT_MAX_LENGTH, separator="-"):
    """Turn a title into a URL slug.

    * Accented letters become their base letter ("Crème" -> "creme"); any other character that is not
      ASCII is dropped.
    * The result is lowercase and consists of words of ASCII letters and digits joined by `separator`:
      every run of other characters becomes one separator, and there is no separator at either end.
    * If the slug is longer than `max_length`, it is cut back to the longest run of whole words that fits;
      if even the first word is too long, that word is cut to `max_length` characters.
    * If nothing is left, the slug is "untitled".
    * max_length < 1 raises ValueError.
    """
    if max_length < 1:
        raise ValueError("max_length must be >= 1")
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    words = [w for w in re.sub(r"[^a-z0-9]", " ", plain.lower()).strip().split(" ")]
    words = words if any(words) else []
    if not words:
        return FALLBACK
    slug = separator.join(words)
    if len(slug) <= max_length:
        return slug
    out = ""
    for word in words:
        candidate = word if not out else out + separator + word
        if len(candidate) > max_length:
            break
        out = candidate
    return out or words[0][:max_length]


def unique_slug(text, existing, max_length=DEFAULT_MAX_LENGTH, separator="-"):
    """slugify(text) if that slug is not in `existing`; otherwise the first of slug-2, slug-3, ... (joined with
    `separator`) that is not in `existing`. To make room for the suffix, the slug is first cut to
    max_length - len(suffix) characters (and a separator left at the end of the cut is removed), so the result
    is never longer than `max_length`."""
    slug = slugify(text, max_length, separator)
    if slug not in existing:
        return slug
    n = 2
    while True:
        suffix = separator + str(n)
        candidate = slug[:max_length - len(suffix)].rstrip(separator) + suffix
        if candidate not in existing:
            return candidate
        n += 1
