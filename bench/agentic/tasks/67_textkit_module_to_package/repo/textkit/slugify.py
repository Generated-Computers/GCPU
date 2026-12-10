"""URL slugs."""
import re
import unicodedata

_NON_WORD = re.compile(r"[^a-z0-9]+")


def slugify(text, sep="-", max_len=None):
    """'Hello, Wörld!' -> 'hello-world'. Accents are stripped, runs of other characters become one `sep`.

    With max_len the slug is cut at a separator so that it is at most max_len characters long (a single overlong
    word is cut hard).
    """
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    slug = _NON_WORD.sub(sep, ascii_text.lower()).strip(sep)
    if max_len is not None and len(slug) > max_len:
        cut = slug.rfind(sep, 0, max_len + 1)
        slug = slug[:cut] if cut > 0 else slug[:max_len]
    return slug
