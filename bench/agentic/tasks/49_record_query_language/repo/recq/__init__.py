"""Query JSON-lines records (see README.md)."""
from .fields import MISSING, get_field
from .records import load_jsonl

__all__ = ["MISSING", "get_field", "load_jsonl"]
