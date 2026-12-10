"""JSON config <-> environment variables (see README.md)."""
from .dotenv import dumps, loads
from .flatten import flatten
from .unflatten import unflatten

__all__ = ["dumps", "flatten", "loads", "unflatten"]
