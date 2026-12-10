"""Exceptions raised by pkgres."""


class PkgError(Exception):
    """Base class of all pkgres errors."""


class VersionError(PkgError, ValueError):
    """A version string such as '1.2.x' could not be parsed."""


class RequirementError(PkgError, ValueError):
    """A requirement string such as 'web>=2.0,<3' could not be parsed."""


class IndexFormatError(PkgError):
    """The package index is malformed."""


class UnknownPackage(PkgError, KeyError):
    """The package is not in the index."""

    def __str__(self):
        return "unknown package %r" % self.args[0]


class ResolutionError(PkgError):
    """Raised by the resolver when the requirements cannot be satisfied."""
