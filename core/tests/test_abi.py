"""The Python client's view of the shared-memory ABI matches the C layout."""
import ctypes, sys
sys.path.insert(0, __file__.rsplit("/tests/", 1)[0])
from gcpu_core import abi
from gcpu_core.engine import GcpuBoot, lib


def test_layout():
    L = lib()
    assert L.gcpu_abi_sizes(1) == 128 and L.gcpu_abi_sizes(2) == abi.TOK_DTYPE.itemsize == 32
    assert L.gcpu_abi_sizes(3) == ctypes.sizeof(GcpuBoot)
    assert L.gcpu_abi_sizes(4) == len(abi.STATS) and L.gcpu_abi_sizes(5) == abi.ABI_VERSION
    o = (ctypes.c_uint32 * 10)(); n = L.gcpu_ctrl_offsets(o)
    names = ["lane_in", "lane_out", "stop", "nlanes", "ctrl_bytes", "heartbeat", "state", "stat", "nblocks",
             "lane_locked"][:n]
    want = dict(abi.OFF, ctrl_bytes=abi.CTRL_BYTES)
    assert {n: o[i] for i, n in enumerate(names)} == {n: want[n] for n in names}, (list(o), want)
    assert L.gcpu_abi_sizes(0) == abi.CTRL_BYTES
    import re
    h = open(__file__.rsplit("/tests/", 1)[0] + "/csrc/abi.h").read()
    assert int(re.search(r"#define GCPU_TOP_K_MAX (\d+)u", h).group(1)) == abi.TOP_K_MAX


if __name__ == "__main__":
    test_layout(); print("abi layout ok")
