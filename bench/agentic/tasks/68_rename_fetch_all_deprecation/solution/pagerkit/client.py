"""The API client."""
import warnings

from .errors import NotFound
from .transport import MAX_LIMIT

_UNSET = object()


class Client:
    """Client for the Pager records API.

    The API's list endpoints are paginated; the methods here make as many requests as needed and return plain lists.
    """

    def __init__(self, transport):
        self.transport = transport

    def list_items(self, resource, batch_size=_UNSET, filters=None, *, page_size=_UNSET):
        """Return every record of `resource`, requesting `batch_size` records per API call (1..100, default 50).

        `filters` is an optional dict of field -> value; only records with all those values are returned.
        `page_size` is a deprecated alias of `batch_size` (DeprecationWarning; TypeError if both are given).
        """
        if page_size is not _UNSET:
            if batch_size is not _UNSET:
                raise TypeError("list_items() got both 'batch_size' and its deprecated alias 'page_size'")
            warnings.warn("the 'page_size' argument is deprecated; use 'batch_size' instead",
                          DeprecationWarning, stacklevel=2)
            batch_size = page_size
        if batch_size is _UNSET:
            batch_size = 50
        return self._list_items(resource, batch_size, filters)

    def fetch_all(self, resource, page_size=50, filters=None):
        """Deprecated alias of list_items() (whose `page_size` parameter is now called `batch_size`)."""
        warnings.warn("Client.fetch_all() is deprecated; use Client.list_items() instead",
                      DeprecationWarning, stacklevel=2)
        return self._list_items(resource, page_size, filters)

    def _list_items(self, resource, batch_size, filters):
        if not 1 <= batch_size <= MAX_LIMIT:
            raise ValueError("batch_size must be between 1 and %d, got %r" % (MAX_LIMIT, batch_size))
        items, offset = [], 0
        while offset is not None:
            page = self.transport.get_page(resource, offset, batch_size, filters)
            items.extend(page["items"])
            offset = page["next_offset"]
        return items

    def get(self, resource, record_id):
        """One record by id; raises NotFound when there is none."""
        for record in self.list_items(resource, batch_size=MAX_LIMIT, filters={"id": record_id}):
            return record
        raise NotFound("%s %r not found" % (resource, record_id))

    def count(self, resource, filters=None):
        """Number of records (with the optional filters)."""
        return len(self.list_items(resource, batch_size=MAX_LIMIT, filters=filters))
