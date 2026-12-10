"""Transports perform the raw API requests. FakeTransport serves records from memory (tests, examples, demos)."""
import json

from .errors import ApiError, NotFound

MAX_LIMIT = 100


def _matches(record, filters):
    return all(record.get(k) == v for k, v in (filters or {}).items())


class FakeTransport:
    """In-memory stand-in for the HTTP API.

    `data` maps a resource name to a list of records (dicts with an "id"). Every request is recorded in `calls` as a
    (resource, offset, limit) tuple, which lets tests check how many records were requested per call.
    """

    def __init__(self, data):
        self.data = data
        self.calls = []

    @classmethod
    def from_json_file(cls, path):
        with open(path) as f:
            return cls(json.load(f))

    def get_page(self, resource, offset, limit, filters=None):
        """One API call: up to `limit` records starting at `offset` (after filtering).

        Returns {"items": [...], "next_offset": int or None}.
        """
        if resource not in self.data:
            raise NotFound("unknown resource %r" % resource)
        if not 1 <= limit <= MAX_LIMIT:
            raise ApiError("limit must be between 1 and %d" % MAX_LIMIT)
        self.calls.append((resource, offset, limit))
        records = [r for r in self.data[resource] if _matches(r, filters)]
        end = offset + limit
        return {"items": [dict(r) for r in records[offset:end]], "next_offset": end if end < len(records) else None}
