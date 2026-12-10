"""Output formats. Each renderer module has ``render(invoice, totals) -> str``."""
from . import csvout, markdown, text

RENDERERS = {"text": text.render, "md": markdown.render, "csv": csvout.render}


def render(invoice, totals, fmt="text"):
    """Render an invoice and its totals (from compute_totals) in format ``fmt``."""
    try:
        fn = RENDERERS[fmt]
    except KeyError:
        raise ValueError("unknown format %r (known: %s)" % (fmt, ", ".join(sorted(RENDERERS))))
    return fn(invoice, totals)
