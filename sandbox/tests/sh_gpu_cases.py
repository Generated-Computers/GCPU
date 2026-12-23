"""Write the cases file of csrc/sh_gpu_test (GPU vs host build of the same shell code): the sh_diff fixture and its
unit + language cases, optionally the escalation corpus commands (escal_corpus.jsonl, run on the sh_diff fixture).

  python3 sh_gpu_cases.py OUT.bin [--corpus]
  csrc/sh_gpu_test OUT.bin 64 8192        # grid, per-thread stack bytes (sm_80: 6144 is enough; sm_103's frames
                                          # are larger and 20 commands decline at 6144)

format: u32 nfix, (u32 plen, path, u32 dlen | 0xFFFFFFFF for a directory, data)*, u32 ncases, (u32 len, cmd)*
"""
import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sh_diff  # noqa: E402


def main():
    out = sys.argv[1]
    cmds = [c for c in sh_diff.join_multiline(sh_diff.CASES)] + list(sh_diff.LANG_CASES)
    if "--corpus" in sys.argv:
        for line in open(os.path.join(HERE, "escal_corpus.jsonl")):
            cmds.append(json.loads(line)["cmd"])
    if "--git" in sys.argv:
        # git scripts of tests/git_diff.py (--cases-out FILE): each one first writes its own files (in a fresh dir)
        gpath = sys.argv[sys.argv.index("--git") + 1]
        for line in open(gpath):
            c = json.loads(line)
            pre = ["mkdir -p /workspace/g && cd /workspace/g"]
            for p, h in sorted(c["files"].items()):
                if p.endswith("/"):
                    pre.append("mkdir -p '%s'" % p)
                    continue
                data = bytes.fromhex(h)
                d = "/".join(p.split("/")[:-1])
                esc = "".join("\\%03o" % ch for ch in data)
                pre.append(("mkdir -p '%s' && " % d if d else "") + "printf '%s' > '%s'" % (esc, p))
            cmds.append("\n".join(pre) + "\n" + c["script"].replace("cd /workspace\n", "cd /workspace/g\n").replace("; cd /workspace", "; cd /workspace/g"))
    b = bytearray()
    fix = [("/workspace/" + p, d.encode()) for p, d in sh_diff.FIXTURE.items()]
    fix += [("/workspace/" + d, None) for d in sh_diff.DIRS]
    b += struct.pack("<I", len(fix))
    for p, d in fix:
        pb = p.encode()
        b += struct.pack("<I", len(pb)) + pb
        if d is None:
            b += struct.pack("<I", 0xFFFFFFFF)
        else:
            b += struct.pack("<I", len(d)) + d
    b += struct.pack("<I", len(cmds))
    for c in cmds:
        cb = c.encode("utf-8", "surrogateescape")
        b += struct.pack("<I", len(cb)) + cb
    open(out, "wb").write(bytes(b))
    print("%d fixture entries, %d commands -> %s" % (len(fix), len(cmds), out))


if __name__ == "__main__":
    main()
