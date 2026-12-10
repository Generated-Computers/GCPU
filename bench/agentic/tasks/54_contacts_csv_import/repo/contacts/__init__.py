"""A tiny JSON address book (see README.md)."""
from .store import ContactStore, StoreError
from .validate import valid_email

__all__ = ["ContactStore", "StoreError", "valid_email"]
