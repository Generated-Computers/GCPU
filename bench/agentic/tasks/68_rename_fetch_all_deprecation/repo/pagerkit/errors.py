class ApiError(Exception):
    """The API rejected a request."""


class NotFound(ApiError):
    """The resource or record does not exist."""
