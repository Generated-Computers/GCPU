"""A tiny client around a flaky transport callable."""
import time

from .retry import with_retry


class Client:
    def __init__(self, transport, retries=3, sleep=time.sleep):
        self.transport = transport  # callable(url) -> bytes
        self.retries = retries
        self.sleep = sleep
        self.requests = 0

    def get(self, url):
        def attempt():
            self.requests += 1
            return self.transport(url)

        return with_retry(attempt, self.retries, delay=0.2, exceptions=(IOError, TimeoutError), sleep=self.sleep)

    def get_text(self, url, encoding="utf-8"):
        return self.get(url).decode(encoding)
