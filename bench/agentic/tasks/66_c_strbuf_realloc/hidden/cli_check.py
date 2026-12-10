"""Hidden CLI checks for build/tmpl: generated templates vs. a Python reference expansion."""
import os
import subprocess
import sys
import tempfile

TMPL = sys.argv[1]
ENV = dict(os.environ, MALLOC_CHECK_="3", MALLOC_PERTURB_="165")
failures = []


def expand(text, vars):
    out, p = [], 0
    while True:
        o = text.find("{{", p)
        c = text.find("}}", o + 2) if o >= 0 else -1
        if c < 0:
            out.append(text[p:])
            return "".join(out)
        out.append(text[p:o])
        name, _, filt = text[o + 2:c].partition("|")
        v = vars[name]
        out.append({"": v, "upper": v.upper(), "quote": '"%s"' % v, "len": str(len(v.encode()))}[filt])
        p = c + 2


def run(label, files, vars, want_rc=0):
    d = tempfile.mkdtemp()
    paths = []
    for i, text in enumerate(files):
        p = os.path.join(d, "t%d.tmpl" % i)
        with open(p, "w") as f:
            f.write(text)
        paths.append(p)
    args = [TMPL]
    for k, v in vars:
        args += ["-D", "%s=%s" % (k, v)]
    r = subprocess.run(args + paths, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=ENV, timeout=20)
    if want_rc != 0:
        if r.returncode != want_rc or r.stdout:
            failures.append("%s: want exit %d and no output, got exit %d, %d bytes" % (label, want_rc, r.returncode,
                                                                                         len(r.stdout)))
        return
    want = "".join(expand(t, dict(vars)) for t in files)
    if r.returncode != 0:
        failures.append("%s: exit status %d: %s" % (label, r.returncode, r.stderr.decode(errors="replace")[:200]))
    elif r.stdout.decode(errors="replace") != want:
        got = r.stdout.decode(errors="replace")
        i = next((k for k in range(min(len(got), len(want))) if got[k] != want[k]), min(len(got), len(want)))
        failures.append("%s: output differs at byte %d: got %r, want %r" % (label, i, got[i:i + 60], want[i:i + 60]))


who = "the-quick-brown-fox-jumps-over-the-lazy-dog-again-and-again"
items = "".join("Item %d: {{who|upper}} / {{a}}\n" % i for i in range(120))
run("items", [items], [("a", "1"), ("who", who)])
run("items twice", [items, items], [("a", "1"), ("who", who)])
for n in (100, 300, 1000, 5000):
    run("quote %d" % n, ["msg: {{msg|quote}} ({{msg|len}} bytes)\n"], [("msg", "m" * n)])
words = ["alpha", "Beta", "gamma-delta", "x" * 333, "Mixed Case Words " * 20]
vars = [("v%d" % i, w) for i, w in enumerate(words)]
rng = 12345
parts = []
for i in range(3000):
    rng = (rng * 1103515245 + 12345) % 2 ** 31
    k = rng % len(words)
    f = ["", "|upper", "|quote", "|len"][(rng >> 8) % 4]
    parts.append("{{v%d%s}}%s" % (k, f, " " if i % 7 else "\n"))
big = "".join(parts)
run("big mixed", [big], vars)
run("big mixed, three files", [big[:5000] + "\n", "plain text {{ not closed\n", big], vars)
run("small", ["{{a}}{{a|upper}}{{a|quote}}{{a|len}}"], [("a", "zz"), ("a", "Last wins")])
run("undefined", ["ok {{a}} {{missing}}\n"], [("a", "1")], want_rc=1)
run("undefined in 2nd file", [items, "{{who|nofilter}}"], [("a", "1"), ("who", who)], want_rc=1)

if failures:
    print("\n".join(failures))
    sys.exit(1)
print("cli checks passed")
