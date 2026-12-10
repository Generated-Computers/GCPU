# Using pagerkit

## Creating a client

```python
from pagerkit import Client, FakeTransport

client = Client(FakeTransport.from_json_file("data/demo.json"))
```

Real deployments pass an HTTP transport; `FakeTransport` serves records from memory and records every API call in
`transport.calls`, which is handy in tests.

## Listing records

The API's list endpoints are paginated: one call returns at most 100 records. `Client.list_items()` makes as many
calls as needed and returns a plain list:

```python
users = client.list_items("users")                                   # 50 records per call
active = client.list_items("users", batch_size=100, filters={"active": True})
```

- `resource`: the resource name (`"users"`, `"orders"`, ...)
- `batch_size`: records requested per API call, 1 to 100 (default 50); `ValueError` otherwise
- `filters`: optional dict; only records whose fields have exactly these values are returned

`Client.get(resource, id)` returns one record (or raises `NotFound`); `Client.count(resource, filters=None)` counts
records.

## Helpers

- `pagerkit.sync.sync_resource(client, resource, store, batch_size=100)` mirrors a resource into a dict
- `pagerkit.export.export_csv(client, resource, fields, out, batch_size=50, filters=None)` writes CSV
- `pagerkit.stats.count_by(client, resource, field)` and `top_values(client, resource, field, n=3)`

## Command line

```
python3 -m pagerkit --data data/demo.json list users --batch-size 20 --filter team=core
python3 -m pagerkit --data data/demo.json export orders --fields id,status,total --batch-size 50
python3 -m pagerkit --data data/demo.json top orders status -n 2
```

`--batch-size` sets the number of records per API call for `list` and `export` (default 50).
