"""lintkit: a small, plugin-based linter for text files. See docs/rules/README.md for the rules."""
from .core import Finding, lint_file, lint_text  # noqa: F401

__version__ = "2.1.0"
