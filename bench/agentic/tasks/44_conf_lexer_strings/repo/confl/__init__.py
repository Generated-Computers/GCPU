"""confl: a small configuration language (see README.md)."""
from .dump import dumps
from .errors import ConfError
from .lexer import Lexer, Token
from .parser import Parser


def loads(text):
    return Parser(Lexer(text).tokens()).parse()


def load(path):
    with open(path, encoding="utf-8") as f:
        return loads(f.read())


__all__ = ["ConfError", "Lexer", "Parser", "Token", "dumps", "load", "loads"]
