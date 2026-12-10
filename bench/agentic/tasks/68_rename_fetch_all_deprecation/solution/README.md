# pagerkit

A small Python client for the Pager records API. The API's list endpoints are paginated; pagerkit hides that.

```python
from pagerkit import Client, FakeTransport

client = Client(FakeTransport.from_json_file("data/demo.json"))
for user in client.list_items("users", batch_size=20):
    print(user["name"])
```

See `docs/usage.md` for the full API and the command line (`python3 -m pagerkit`), and `examples/` for runnable
scripts.

## Development

```
python3 -m unittest discover -s tests
python3 examples/list_users.py
python3 examples/export_orders.py
```
