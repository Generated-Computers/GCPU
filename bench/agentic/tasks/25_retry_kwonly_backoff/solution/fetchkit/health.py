"""Health checks with a second chance."""
import time

from .retry import with_retry


def check_all(checks, sleep=time.sleep):
    """checks: {name: callable() -> bool}. Each check gets 2 attempts; any exception
    counts as a failed attempt. Returns {name: bool}."""
    results = {}
    for name, check in sorted(checks.items()):
        try:
            results[name] = bool(with_retry(check, 2, delay=0.0, exceptions=(Exception,), sleep=sleep))
        except Exception:
            results[name] = False
    return results
