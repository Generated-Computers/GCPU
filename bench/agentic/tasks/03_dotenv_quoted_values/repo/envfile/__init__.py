"""envfile: a small .env parser."""
from .errors import EnvSyntaxError
from .loader import load, load_into_environ
from .parser import parse

__all__ = ["EnvSyntaxError", "load", "load_into_environ", "parse"]
