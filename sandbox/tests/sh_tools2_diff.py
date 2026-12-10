"""Differential test of the 2026-12-10 GPU shell additions (sed rewrite, awk -f, jq options, [[ =~ ]], PIPESTATUS,
time / timeout / env / trap / mapfile / set -x, stat, file, comm, paste, rev, tac, base64, fold, bc, gzip / zcat /
tar, ...) against bash + GNU tools in the jail, on sh_diff's fixture plus .gz / .tar files.

  python3 tests/sh_tools2_diff.py [--lib csrc/libsbx_host.so]
Cases: tests/sh_tools2_cases.txt (one command per line; heredocs as in sh_diff). GPU-only forms (stat times, gzip
compression, find /, type, ...) are not compared here: they have no jail reference.
"""
import argparse, gzip, io, json, os, sys, tarfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "py"))
import sh_diff, jail  # noqa: E402


def fixture():
    f = {k: v.encode() for k, v in sh_diff.FIXTURE.items()}
    f["logs/a.log.gz"] = gzip.compress(b"line1\nline2\n" * 50, mtime=0)
    f["two.gz"] = gzip.compress(b"x\n", mtime=0) + gzip.compress(b"y\n", mtime=0)
    b = io.BytesIO()
    with tarfile.open(fileobj=b, mode="w", format=tarfile.GNU_FORMAT) as t:
        for name, data in [("pkg/a.txt", b"A\n"), ("pkg/sub/b.txt", b"BB\n"), ("pkg/" + "l" * 120 + ".txt", b"long\n")]:
            ti = tarfile.TarInfo(name); ti.size = len(data); ti.mode = 0o644; t.addfile(ti, io.BytesIO(data))
    f["t.tar"] = b.getvalue(); f["t.tar.gz"] = gzip.compress(b.getvalue(), mtime=0)
    return f


EXTRA = ["zcat logs/a.log.gz | head -3", "zcat two.gz", "gunzip logs/a.log.gz; ls logs; head -2 logs/a.log",
         "gzip -d two.gz; cat two", "gunzip -k two.gz; ls two*", "cat two.gz | gunzip", "tar -tf t.tar", "tar tf t.tar",
         "tar -tzf t.tar.gz", "tar -xf t.tar; find pkg | sort", "tar -xzf t.tar.gz && cat pkg/sub/b.txt",
         "mkdir out; tar -xf t.tar -C out; ls -R out", "tar -xvf t.tar", "tar -tf t.tar nope; echo $?", "zcat nope.gz; echo $?",
         "zcat README.md; echo $?"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default=os.path.join(HERE, "..", "csrc", "libsbx_host.so"))
    ap.add_argument("--show", type=int, default=12)
    a = ap.parse_args()
    lines = open(os.path.join(HERE, "sh_tools2_cases.txt")).read().split("\n")
    cases = [c for c in sh_diff.join_multiline(lines) if c.strip()] + EXTRA
    g = sh_diff.Gpu(a.lib); jl = jail.Jail(limits={"disk": "64m", "wall_s": 20, "cpu_s": 10})
    files = fixture(); res = {"pass": 0, "fail": 0, "unsupported": 0}; why = {}; shown = 0
    for cmd in cases:
        st, out, gf, gd, w = g.run(cmd, files, sh_diff.DIRS)
        if st == 1000:
            res["unsupported"] += 1; why[w] = why.get(w, 0) + 1; continue
        r = jail.Jail.run(jl, "exec 2>&1; cd /workspace; " + cmd, files=files, shell="/bin/bash", dirs=sh_diff.DIRS)
        jf = {p: d for p, d in files.items() if p not in r["deleted"]}; jf.update(r["changed"])
        ok = (r["exit"] == st and sh_diff.normalize(cmd, r["out"]) == sh_diff.normalize(cmd, out.decode("utf-8", "replace"))
              and jf == gf and set(r["dirs"]) == (gd | sh_diff.parent_dirs(gf)))
        res["pass" if ok else "fail"] += 1
        if not ok and shown < a.show:
            shown += 1
            print("FAIL %r\n   gpu [%d] %r\n   bash[%d] %r" % (cmd[:160], st, out[:300], r["exit"], r["out"][:300]))
    print(json.dumps(res))
    print("unsupported reasons:", sorted(why.items(), key=lambda x: -x[1]))


if __name__ == "__main__":
    main()
