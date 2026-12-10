class FetchError(Exception):
    """Base class of all webfetch errors."""


class TransientError(FetchError):
    """A failure that may go away if the request is repeated (5xx, 429, connection problems)."""


class PermanentError(FetchError):
    """A failure that will not go away by repeating the request (4xx other than 429)."""
