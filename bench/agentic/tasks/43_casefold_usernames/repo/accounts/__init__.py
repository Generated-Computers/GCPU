"""Tiny user registry (see README.md)."""
from .errors import AccountError, DuplicateUser, InvalidUsername, UnknownUser
from .normalize import canonical, check_username
from .registry import Registry, User
from .search import search

__all__ = ["AccountError", "DuplicateUser", "InvalidUsername", "UnknownUser", "canonical", "check_username",
           "Registry", "User", "search"]
