"""The Client: URL building, calling the transport and mapping results to errors."""
import collections

from .errors import PermanentError, TransientError

Response = collections.namedtuple("Response", ["status", "body"])


class Client:
    def __init__(self, transport, base_url="", timeout=10.0):
        if timeout <= 0:
            raise ValueError("timeout must be > 0")
        self.transport = transport
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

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
        """GET path (relative to base_url, or an absolute URL) and return the body."""
        return self._attempt(self.url(path))
