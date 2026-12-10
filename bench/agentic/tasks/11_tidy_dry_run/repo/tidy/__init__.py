"""tidy: remove build and editor junk below a directory."""
from .core import DEFAULT_DIRS, DEFAULT_PATTERNS, find_junk, remove_paths

__version__ = "0.3.1"
__all__ = ["DEFAULT_DIRS", "DEFAULT_PATTERNS", "find_junk", "remove_paths"]
