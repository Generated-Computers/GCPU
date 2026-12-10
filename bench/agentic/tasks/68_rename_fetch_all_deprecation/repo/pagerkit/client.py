"""The API client."""
from .errors import NotFound
from .transport import MAX_LIMIT


class Client:
    """Client for the Pager records API.

    The API's list endpoints are paginated; the methods here make as many requests as needed and return plain lists.
    """

    def __init__(self, transport):
        self.transport = transport

    def fetch_all(self, resource, page_size=50, filters=None):
        """Return every record of `resource`, requesting `page_size` records per API call (1..100).

        `filters` is an optional dict of field -> value; only records with all those values are returned.
        """
        if not 1 <= page_size <= MAX_LIMIT:
            raise ValueError("page_size must be between 1 and %d, got %r" % (MAX_LIMIT, page_size))
        items, offset = [], 0
        while offset is not None:
            page = self.transport.get_page(resource, offset, page_size, filters)
            items.extend(page["items"])
            offset = page["next_offset"]
        return items

    def get(self, resource, record_id):
        """One record by id; raises NotFound when there is none."""
        for record in self.fetch_all(resource, page_size=MAX_LIMIT, filters={"id": record_id}):
            return record
        raise NotFound("%s %r not found" % (resource, record_id))

    def count(self, resource, filters=None):
        """Number of records (with the optional filters)."""
        return len(self.fetch_all(resource, page_size=MAX_LIMIT, filters=filters))
