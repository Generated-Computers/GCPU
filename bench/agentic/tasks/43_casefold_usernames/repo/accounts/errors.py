class AccountError(Exception):
    """Base class of the registry errors."""


class DuplicateUser(AccountError):
    pass


class UnknownUser(AccountError):
    pass


class InvalidUsername(AccountError):
    pass
