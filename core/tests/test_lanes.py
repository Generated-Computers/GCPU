"""Lane ownership (gcpu_core.abi.claim_lane) on a fake region, no engine: a dead client's lane is freed, a live one's
and an unlocked one's (agentd, gcpu-rdma) are not, two clients of one process hold separate lanes, and a claim waits
for two engine iterations."""
import fcntl, mmap, os, signal, subprocess, sys, tempfile, threading, time
sys.path.insert(0, __file__.rsplit("/tests/", 1)[0])
import numpy as np
from gcpu_core import abi
from gcpu_core.abi import OFF, CLIENT_OFF

NL = 4


def region(path):
    with open(path, "wb") as f:
        f.write(b"\0" * 4096)
    fd = os.open(path, os.O_RDWR)
    mm = mmap.mmap(fd, 4096)
    u64 = np.frombuffer(mm, np.uint64)
    for c in range(NL):
        u64[(OFF["lane_in"] + 16 * c) // 8 + 1] = CLIENT_OFF
        u64[(OFF["lane_out"] + 16 * c) // 8 + 1] = 100 + c        # tok_tail: a new owner's head starts here
    return fd, mm, u64


def head(u64, c):
    return int(u64[(OFF["lane_in"] + 16 * c) // 8 + 1])


def claim(fd, u64):
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        return abi.claim_lane(u64, NL, fd=fd)
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)


CHILD = r"""
import fcntl, mmap, os, sys, time
sys.path.insert(0, sys.argv[2])
import numpy as np
from gcpu_core import abi
fd = os.open(sys.argv[1], os.O_RDWR); u64 = np.frombuffer(mmap.mmap(fd, 4096), np.uint64)
fcntl.flock(fd, fcntl.LOCK_EX); lane = abi.claim_lane(u64, 4, fd=fd); fcntl.flock(fd, fcntl.LOCK_UN)
print(lane, flush=True); time.sleep(60)
"""


def main():
    d = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
    path = os.path.join(d, "gcpu_lanes")
    fd, mm, u64 = region(path)
    stop = threading.Event()

    def engine():                                   # the resident loop's heartbeat
        while not stop.is_set():
            u64[OFF["heartbeat"] // 8] += 1
            time.sleep(0.001)
    threading.Thread(target=engine, daemon=True).start()
    try:
        # a claim takes the first free lane, starts at its tail, sets its bit, and waits two iterations
        h0 = int(u64[OFF["heartbeat"] // 8])
        assert claim(fd, u64) == 0 and head(u64, 0) == 100
        assert int(u64[OFF["heartbeat"] // 8]) >= h0 + 2
        assert int(u64[OFF["lane_locked"] // 8]) == 1

        # a second client of this process (its own open file) does not share the first one's lock
        fd2 = os.open(path, os.O_RDWR)
        assert claim(fd2, u64) == 1                 # lane 0 is live: not freed
        assert head(u64, 0) == 100 and int(u64[OFF["lane_locked"] // 8]) == 3

        # an agentd-style owner (no lock, bit 0) is never taken for dead
        u64[(OFF["lane_in"] + 32) // 8 + 1] = 102   # lane 2 claimed without a lock

        # a client that dies keeps its lane until the next claim frees it
        p = subprocess.Popen([sys.executable, "-c", CHILD, path, __file__.rsplit("/tests/", 1)[0]],
                             stdout=subprocess.PIPE, text=True)
        assert p.stdout.readline().strip() == "3"
        assert int(u64[OFF["lane_locked"] // 8]) == 0b1011
        os.kill(p.pid, signal.SIGKILL); p.wait()
        probe, t0 = os.open(path, os.O_RDWR), time.time()   # the kernel drops a dead process's lock with its
        while not abi._lane_lock(probe, 3):                   # mapping, which can take some ms after wait()
            assert time.time() - t0 < 5, "dead client's lock still held"
            time.sleep(0.001)
        os.close(probe)
        assert head(u64, 3) == 103                  # still owned: nobody has looked yet
        os.close(fd2)                               # lane 1's client goes away without close(): bit set, no lock
        lane = claim(os.open(path, os.O_RDWR), u64)   # a new client (its own open file, as abi.Client has)
        assert lane == 1, lane                      # lanes 1 and 3 freed (dead), lane 1 claimed again
        assert head(u64, 3) == CLIENT_OFF and head(u64, 2) == 102 and head(u64, 0) == 100, [head(u64, c) for c in range(NL)]
        assert int(u64[OFF["lane_locked"] // 8]) == 0b0011

        # a claim does not wait forever when the loop has stopped
        stop.set(); time.sleep(0.01)
        fd3 = os.open(path, os.O_RDWR)
        fcntl.flock(fd3, fcntl.LOCK_EX)
        try:
            abi.claim_lane(u64, NL, fd=fd3, wait_s=0.05)
            raise AssertionError("claimed with a stopped engine")
        except TimeoutError:
            pass
        assert head(u64, 3) == CLIENT_OFF           # the lane was not taken
        assert abi._lane_lock(os.open(path, os.O_RDWR), 3)   # nor its lock kept
    finally:
        stop.set()
    print("lanes: ok")


if __name__ == "__main__":
    main()
