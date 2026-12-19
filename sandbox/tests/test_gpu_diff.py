#!/usr/bin/env python3
"""gpu_diff.unified_diff makes patches that `git apply` turns back into exactly the new files (the agent API's and the
sandbox API's /diff). git here is only the test's referee."""
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "py"))
import gpu_diff  # noqa: E402

CASES = {
    "form feed": (b"import os\n\x0c\ndef f():\n    return 1\n", b"import os\n\x0c\ndef f():\n    return 2\n"),
    "U+2028 in a string": ("s = 'a\u2028b'\nx = 1\n".encode(), "s = 'a\u2028b'\nx = 2\n".encode()),
    "lone CR": (b"a\rb\nc\n", b"a\rb\nC\n"),
    "CRLF": (b"a\r\nb\r\n", b"a\r\nB\r\n"),
    "x1c-x1e, x85": ("a\x1cb\x1dc\x1ed\x85e\nz\n".encode(), "a\x1cb\x1dc\x1ed\x85e\nZ\n".encode()),
    "no newline at end": (b"a\nb", b"a\nc"),
    "newline added at end": (b"a\nb", b"a\nb\n"),
    "new file": (None, b"hello\nworld\n"),
    "deleted file": (b"bye\n", None),
    "empty to text": (b"", b"x\n"),
    "latin-1 (not UTF-8)": (b"caf\xe9\n", b"caf\xe9s\n"),
    "NUL bytes": (b"\x00\x01", b"\x00\x02"),
}


def main():
    bad = 0
    for name, (old, new) in CASES.items():
        with tempfile.TemporaryDirectory() as d:
            if old is not None:
                open(os.path.join(d, "f"), "wb").write(old)
            patch = gpu_diff.unified_diff({} if old is None else {"f": old}, {} if new is None else {"f": new},
                                          ["f"] if new is None else [])
            binary = "Binary files" in patch
            if binary:                                  # carried as a binary note: the API marks it, nothing to apply
                ok = old is not None and new is not None and (b"\x00" in old + new or not _utf8(old + new))
            else:
                r = subprocess.run(["git", "apply", "--unsafe-paths", "-"], cwd=d, input=patch.encode(),
                                   capture_output=True)
                p = os.path.join(d, "f")
                got = open(p, "rb").read() if os.path.exists(p) else None
                ok = r.returncode == 0 and got == new
                if not ok:
                    print("   git apply rc=%d %s" % (r.returncode, r.stderr.decode()[:200]))
            print("%-24s %s" % (name, "PASS" if ok else "FAIL"))
            bad += not ok
    print("gpu_diff: %d/%d" % (len(CASES) - bad, len(CASES)))
    return 1 if bad else 0


def _utf8(b):
    try:
        b.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


if __name__ == "__main__":
    sys.exit(main())
