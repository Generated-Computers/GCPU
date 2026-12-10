"""usage: check_release.py snapshot APPDIR OUT.json
          check_release.py verify VERSION EXPECTED.sha256 APPDIR LABEL
verify: dist/app-VERSION.tar.gz (entries, order, owner, mode, mtime, contents) and dist/app-VERSION.sha256"""
import hashlib, json, os, sys, tarfile

MTIME = 1704067200  # 2024-01-01 00:00:00 UTC


def snapshot(app):
    out = {}
    for d, _, fs in os.walk(app):
        for f in fs:
            p = os.path.join(d, f)
            out[os.path.relpath(p, app)] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return out


def fail(label, msgs):
    print("FAIL (%s): %s" % (label, "\n  ".join(msgs[:15])))
    sys.exit(1)


if sys.argv[1] == "snapshot":
    json.dump(snapshot(sys.argv[2]), open(sys.argv[3], "w"))
    sys.exit(0)

_, _, ver, expf, app, label = sys.argv
name = "app-" + ver
tgz, man = "dist/%s.tar.gz" % name, "dist/%s.sha256" % name
bad = []
for p in (tgz, man):
    if not os.path.isfile(p):
        bad.append("%s missing (dist/ has: %s)" % (p, sorted(os.listdir("dist")) if os.path.isdir("dist") else "no dist/"))
if bad:
    fail(label, bad)
exp_lines = open(expf, encoding="utf-8").read().splitlines()
exp_names = [l.split("  ", 1)[1] for l in exp_lines]
try:
    tf = tarfile.open(tgz, "r:gz")
    members = tf.getmembers()
except Exception as e:  # noqa
    fail(label, ["%s is not a readable .tar.gz: %s" % (tgz, e)])
names = [m.name for m in members]
if names != exp_names:
    extra = [n for n in names if n not in exp_names]
    missing = [n for n in exp_names if n not in names]
    if extra or missing:
        bad.append("archive entries differ: unexpected %s, missing %s" % (extra[:8], missing[:8]))
    else:
        bad.append("archive entries are not in byte order of their names: %s" % names)
for m in members:
    if not m.isreg():
        continue
    if m.uid != 0 or m.gid != 0:
        bad.append("%s: owner %d:%d, expected 0:0" % (m.name, m.uid, m.gid))
    if m.mode & 0o7777 != 0o644:
        bad.append("%s: mode %o, expected 644" % (m.name, m.mode & 0o7777))
    if m.mtime != MTIME:
        bad.append("%s: mtime %d, expected %d (2024-01-01 00:00:00 UTC)" % (m.name, m.mtime, MTIME))
    rel = m.name.split("/", 1)[1] if "/" in m.name else m.name
    src = os.path.join(app, rel)
    if os.path.isfile(src) and tf.extractfile(m).read() != open(src, "rb").read():
        bad.append("%s: content differs from %s" % (m.name, src))
for m in members:
    if not m.isreg():
        bad.append("%s: not a regular file entry (only files may be in the archive)" % m.name)
got = open(man, "rb").read().decode("utf-8", "replace").replace("\r\n", "\n").rstrip("\n").split("\n")
if got != exp_lines:
    diff = [("line %d: got %r expected %r" % (i + 1, g, e)) for i, (g, e) in enumerate(zip(got, exp_lines)) if g != e]
    bad.append("%s differs from the expected manifest (%d lines, expected %d)%s" % (
        man, len(got), len(exp_lines), ("; " + diff[0]) if diff else ""))
if bad:
    fail(label, bad)
