"""Simple aggregations over a resource."""
from collections import Counter


def count_by(client, resource, field, filters=None):
    """Counter of the values of `field` over all records of `resource`."""
    return Counter(r.get(field) for r in client.list_items(resource, filters=filters))


def top_values(client, resource, field, n=3):
    """The n most common values of `field` as (value, count) pairs, most common first (ties: smaller value first)."""
    counts = count_by(client, resource, field)
    return sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0])))[:n]
