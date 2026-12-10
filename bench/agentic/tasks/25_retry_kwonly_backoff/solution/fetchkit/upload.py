"""Uploading blobs through a send callable."""
import time

from .retry import with_retry


def upload(blob, send, attempts=4, sleep=time.sleep):
    """send(blob) with retries; returns whatever send returns."""
    if not blob:
        raise ValueError("refusing to upload an empty blob")
    return with_retry(lambda: send(blob), attempts, delay=0.1, exceptions=(IOError, TimeoutError), sleep=sleep)
