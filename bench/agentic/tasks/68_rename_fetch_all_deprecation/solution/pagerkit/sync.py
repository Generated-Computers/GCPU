"""Mirror API records into a local store."""


def sync_resource(client, resource, store, batch_size=100):
    """Make `store` (a dict mapping id -> record) an exact copy of the records of `resource`.

    `batch_size` records are requested per API call. Returns a dict with the numbers of records "added", "updated"
    (changed since the last sync) and "removed" (gone upstream).
    """
    fresh = {r["id"]: r for r in client.list_items(resource, batch_size=batch_size)}
    added = sum(1 for k in fresh if k not in store)
    updated = sum(1 for k, r in fresh.items() if k in store and store[k] != r)
    removed = [k for k in store if k not in fresh]
    for k in removed:
        del store[k]
    store.update(fresh)
    return {"added": added, "updated": updated, "removed": len(removed)}
