"""webfetch: a tiny HTTP GET client with pluggable transports."""
from .client import Client, Response
from .errors import FetchError, PermanentError, TransientError

__all__ = ["Client", "FetchError", "PermanentError", "Response", "TransientError"]
