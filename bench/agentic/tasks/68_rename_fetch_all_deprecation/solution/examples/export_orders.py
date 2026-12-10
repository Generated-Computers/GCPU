"""Example: export the open orders as CSV and show the order totals per status.

    python3 examples/export_orders.py
"""
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from pagerkit import Client, FakeTransport  # noqa: E402
from pagerkit.export import export_csv  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "demo.json")


def main():
    client = Client(FakeTransport.from_json_file(DATA))
    export_csv(client, "orders", ["id", "user_id", "total"], sys.stdout, batch_size=5, filters={"status": "open"})
    totals = defaultdict(float)
    for order in client.list_items("orders", 10):
        totals[order["status"]] += order["total"]
    for status in sorted(totals):
        print("%-10s %8.2f" % (status, totals[status]))


if __name__ == "__main__":
    main()
