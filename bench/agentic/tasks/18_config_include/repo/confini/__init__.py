"""confini: a strict INI-style config parser with typed values."""
from .errors import ConfigError
from .loader import load
from .parser import parse_string

__all__ = ["ConfigError", "load", "parse_string"]
