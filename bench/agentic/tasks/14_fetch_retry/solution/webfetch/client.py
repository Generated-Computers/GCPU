"""The Client: URL building, calling the transport and mapping results to errors."""
import collections
import time

from .errors import PermanentError, TransientError

Response = collections.namedtuple("Response", ["status", "body"])


class Client:
    def __init__(self, transport, base_url="", timeout=10.0, retries=0, backoff=0.5, sleep=time.sleep):
        if timeout <= 0:
            raise ValueError("timeout must be > 0")
        if retries < 0:
            raise ValueError("retries must be >= 0")
        if backoff < 0:
            raise ValueError("backoff must be >= 0")
        self.transport = transport
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.retries = retries
        self.backoff = backoff
        self.sleep = sleep

    def url(self, path):
        if "://" in path or not self.base_url:
            return path
        return self.base_url + "/" + path.lstrip("/")

    def _attempt(self, url):
        try:
            resp = self.transport(url, timeout=self.timeout)
        except OSError as e:
            raise TransientError("%s: %s" % (url, e)) from e
        if 200 <= resp.status < 300:
            return resp.body
        if resp.status >= 500 or resp.status == 429:
            raise TransientError("HTTP %d for %s" % (resp.status, url))
        raise PermanentError("HTTP %d for %s" % (resp.status, url))

    def get(self, path):
        """GET path (relative to base_url, or an absolute URL) and return the body.

        TransientErrors are retried up to `retries` times, sleeping backoff * 2**(k-1) before the k-th retry."""
        url = self.url(path)
        for k in range(self.retries + 1):
            if k:
                self.sleep(self.backoff * 2 ** (k - 1))
            try:
                return self._attempt(url)
            except TransientError:
                if k == self.retries:
                    raise
