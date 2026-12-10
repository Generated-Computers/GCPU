"""Generate a synthetic booking export for testing: python3 tools/gen_bookings.py N [--seed S] [--rooms R]

Bookings are spread over working days starting 2024-01-01, mostly without overlaps, with a few double bookings
(like the real export). Output is deterministic for a given N, seed and room count."""
import argparse
import random
import sys
from datetime import datetime, timedelta


def generate(n, seed=1, rooms=20, out=sys.stdout):
    rng = random.Random(seed)
    names = ["%s-%d" % (b, 100 + i) for i, b in zip(range(rooms), "ABCDEFGHJK" * 10)]
    cursor = {r: datetime(2024, 1, 1, 8, 0) for r in names}
    out.write("id,room,start,end\n")
    for i in range(1, n + 1):
        room = rng.choice(names)
        t = cursor[room] + timedelta(minutes=rng.choice([0, 0, 0, 15, 30, 60]))
        if t.hour >= 18:
            t = (t + timedelta(days=1)).replace(hour=8, minute=0)
            while t.weekday() >= 5:
                t += timedelta(days=1)
        length = timedelta(minutes=rng.choice([30, 30, 60, 60, 90, 120]))
        start = t
        if rng.random() < 0.01:
            start = t - timedelta(minutes=rng.choice([15, 30, 45, 60, 90]))     # a double booking
        cursor[room] = max(cursor[room], start + length)
        out.write("b%06d,%s,%s,%s\n" % (i, room, start.strftime("%Y-%m-%dT%H:%M"),
                                        (start + length).strftime("%Y-%m-%dT%H:%M")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rooms", type=int, default=20)
    a = ap.parse_args()
    generate(a.n, a.seed, a.rooms)


if __name__ == "__main__":
    main()
