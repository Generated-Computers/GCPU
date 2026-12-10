"""Support-desk queue simulation.

Customers arrive at random (Poisson process) during the opening hours of each day and are served first-come
first-served by the first free agent; service times are exponential. Waiting customers still in the queue at closing
time are served after hours (their wait still counts).

usage: python3 sim.py --config conf.json [--profile NAME] [--seed N] [--verbose]

    --profile   profile name from the config (default: the config's "default_profile")
    --seed      RNG seed (default 0)
    --verbose   print one line per simulated day

The last line printed is always the summary:  mean_wait=<average wait in minutes, 4 decimals>
"""
import argparse
import heapq
import json
import math
import random


def expo(rng, mean):
    return -math.log(1.0 - rng.random()) * mean


def simulate_day(rng, p):
    """returns the list of waiting times (minutes) of one day"""
    open_min = p["hours"] * 60.0
    free_at = [0.0] * p["agents"]           # min-heap of the times each agent becomes free
    heapq.heapify(free_at)
    waits, t = [], 0.0
    while True:
        t += expo(rng, 1.0 / p["arrival_rate"])
        if t >= open_min:
            break
        start = max(t, heapq.heappop(free_at))
        if rng.random() < p.get("callback_share", 0.0):
            service = expo(rng, p["service_mean"] * 1.8)   # callbacks take longer
        else:
            service = expo(rng, p["service_mean"])
        heapq.heappush(free_at, start + service)
        waits.append(start - t)
    return waits


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    conf = json.load(open(a.config))
    name = a.profile or conf["default_profile"]
    p = conf["profiles"][name]
    rng = random.Random(a.seed)
    all_waits = []
    for day in range(1, p["days"] + 1):
        w = simulate_day(rng, p)
        all_waits += w
        if a.verbose:
            print("day %d: %d customers, mean wait %.2f min, max wait %.2f min"
                  % (day, len(w), sum(w) / max(len(w), 1), max(w or [0.0])))
    print("profile=%s seed=%d customers=%d" % (name, a.seed, len(all_waits)))
    print("mean_wait=%.4f" % (sum(all_waits) / max(len(all_waits), 1)))


if __name__ == "__main__":
    main()
