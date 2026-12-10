"""Example: list the active users of the demo data set, two per API call.

    python3 examples/list_users.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from pagerkit import Client, FakeTransport  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "demo.json")


def main():
    transport = FakeTransport.from_json_file(DATA)
    client = Client(transport)
    users = client.list_items("users", batch_size=2, filters={"active": True})
    for user in users:
        print("%-4s %s" % (user["team"], user["name"]))
    print("%d active users in %d API calls" % (len(users), len(transport.calls)))


if __name__ == "__main__":
    main()
