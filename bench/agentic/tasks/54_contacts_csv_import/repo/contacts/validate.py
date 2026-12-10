"""Validation helpers."""
import re

_EMAIL = re.compile(r"[^@\s]+@[^@\s]+\.[A-Za-z]{2,}")


def valid_email(text):
    """True for 'local@domain.tld' style addresses (no spaces, exactly one '@', a dot in the domain)."""
    return bool(_EMAIL.fullmatch(text))


def email_key(email):
    """Key used to compare emails: emails are unique case-insensitively."""
    return email.strip().lower()
