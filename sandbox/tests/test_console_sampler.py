#!/usr/bin/env python3
"""The console samples the system only while someone looks at it: without a viewer once a second and without the GPU
query (it used to sample 4 times a second from the server's start; without pynvml, each sample ran nvidia-smi)."""
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "py"))
from console import web  # noqa: E402


class Obs:
    def __init__(self):
        self.calls = []

    def sample(self, gpu=True):
        self.calls.append((time.time(), gpu))


class Console:
    def __init__(self):
        self.lock, self.quit, self.obs = threading.Lock(), False, Obs()


def main():
    c = Console()
    web.Sampler(c).start()
    time.sleep(2.5)
    idle = list(c.obs.calls)
    assert 2 <= len(idle) <= 4 and not any(g for _, g in idle), idle         # ~1/s, no GPU query
    t0 = time.time()
    web.viewed(c)                                                            # a screen request
    time.sleep(0.15)
    first = [t for t, g in c.obs.calls if g]
    assert first and first[0] - t0 < 0.12, (first, t0)                       # at once, with the GPU
    time.sleep(1.0)
    fast = [t for t, g in c.obs.calls if g and t > t0]
    assert 4 <= len(fast) <= 7, len(fast)                                    # 4 per second while viewed
    c.quit = True
    print("PASS console sampling: %d samples in 2.5 s with nobody viewing (no GPU query); a viewer: at once, then 4/s"
          % len(idle))


if __name__ == "__main__":
    main()
