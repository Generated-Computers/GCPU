"""pagerkit: a small client for the Pager records API (paginated list endpoints)."""
from .client import Client
from .errors import ApiError, NotFound
from .transport import FakeTransport

__version__ = "1.6.0"

__all__ = ["ApiError", "Client", "FakeTransport", "NotFound"]
