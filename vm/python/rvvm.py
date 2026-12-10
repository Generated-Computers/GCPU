"""Thin ctypes wrapper over librvvm.so.

    import rvvm
    b = rvvm.Batch(ram_size=128 << 10)
    p = b.add_program("guests/build/qsort.elf")
    for i in range(1000):
        b.add_hart(p, input=(3).to_bytes(4, "little"))   # per-hart input bytes (a1/a2 at entry)
    res = b.run(tier="jit")                               # "ref" | "cpu" | "gpu" | "jit"
    res[0].status, res[0].exit_code, res[0].icount, res[0].stdout
"""
import ctypes, os
from dataclasses import dataclass, field

_lib = ctypes.CDLL(os.environ.get("RVVM_LIB", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "librvvm.so")))
_lib.rvvm_batch_new.restype = ctypes.c_void_p
_lib.rvvm_batch_new.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
_lib.rvvm_batch_free.argtypes = [ctypes.c_void_p]
_lib.rvvm_last_error.restype = ctypes.c_char_p
_lib.rvvm_add_program_elf.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
_lib.rvvm_add_hart.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
_lib.rvvm_run.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                          ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
_lib.rvvm_hart_result.argtypes = [ctypes.c_void_p, ctypes.c_uint32] + [ctypes.POINTER(ctypes.c_uint32)] * 2 + \
    [ctypes.POINTER(ctypes.c_uint64)] + [ctypes.POINTER(ctypes.c_uint32)] * 4
_lib.rvvm_hart_output.restype = ctypes.c_uint32
_lib.rvvm_hart_output.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_uint32]

STATUS = {0: "running", 1: "exited", 2: "break", 3: "fault"}

@dataclass
class HartResult:
    status: str
    exit_code: int
    icount: int
    pc: int
    cause: int
    tval: int
    regs: list = field(default_factory=list)
    stdout: bytes = b""

class Batch:
    def __init__(self, ram_size=1 << 20, ring_cap=4096):
        self._b = _lib.rvvm_batch_new(ram_size, ring_cap)
        self.n = 0
        self.seconds = 0.0

    def _check(self, r):
        if r < 0:
            raise RuntimeError(_lib.rvvm_last_error().decode())
        return r

    def add_program(self, elf_path):
        return self._check(_lib.rvvm_add_program_elf(self._b, os.fsencode(elf_path)))

    def add_hart(self, prog, input=b""):
        self.n += 1
        return self._check(_lib.rvvm_add_hart(self._b, prog, bytes(input), len(input)))

    def run(self, tier="jit", budget=0, threads=0, device=0, mode=-1, layout=-1, jit_mode=-1):
        sec = ctypes.c_double()
        self._check(_lib.rvvm_run(self._b, tier.encode(), budget, threads or os.cpu_count(), device, mode, layout,
                                  jit_mode, ctypes.byref(sec)))
        self.seconds = sec.value
        out = []
        for h in range(self.n):
            st, ex, pc, ca, tv = (ctypes.c_uint32() for _ in range(5))
            ic = ctypes.c_uint64()
            regs = (ctypes.c_uint32 * 32)()
            _lib.rvvm_hart_result(self._b, h, ctypes.byref(st), ctypes.byref(ex), ctypes.byref(ic), ctypes.byref(pc),
                                  ctypes.byref(ca), ctypes.byref(tv), regs)
            n = _lib.rvvm_hart_output(self._b, h, None, 0)
            buf = ctypes.create_string_buffer(n)
            _lib.rvvm_hart_output(self._b, h, buf, n)
            cause = ca.value if ca.value != 0xffffffff else -1
            out.append(HartResult(STATUS[st.value], ex.value, ic.value, pc.value, cause, tv.value, list(regs), buf.raw[:n]))
        return out

    def __del__(self):
        if getattr(self, "_b", None):
            _lib.rvvm_batch_free(self._b)
            self._b = None
