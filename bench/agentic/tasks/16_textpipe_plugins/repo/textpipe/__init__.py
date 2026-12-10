"""textpipe: chains of text transforms."""
from . import transforms  # noqa: F401  (registers the built-in transforms)
from .registry import TransformError, names, register, run

__all__ = ["TransformError", "names", "register", "run"]
