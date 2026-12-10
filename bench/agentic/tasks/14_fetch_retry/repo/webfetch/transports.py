"""Real transports."""
import urllib.error
import urllib.request

from .client import Response


def urllib_transport(url, timeout):
    """GET url with urllib; HTTP error statuses are returned, not raised."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return Response(r.status, r.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        return Response(e.code, e.read().decode("utf-8", "replace"))
    except urllib.error.URLError as e:
        reason = e.reason if isinstance(e.reason, OSError) else OSError(str(e.reason))
        raise reason
