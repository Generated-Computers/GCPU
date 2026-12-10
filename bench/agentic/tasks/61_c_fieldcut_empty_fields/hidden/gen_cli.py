"""Writes CLI test inputs and the expected fieldcut output (reference semantics) to a directory."""
import os
import random
import sys

out = sys.argv[1]
rng = random.Random(1234)


def ref(text, delim, sel):
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    res = []
    for line in lines:
        f = line.split(delim)
        res.append(delim.join(f[k - 1] if k <= len(f) else "" for k in sel))
    return "".join(r + "\n" for r in res)


def word(maxlen):
    n = rng.randrange(0, maxlen + 1)
    return "".join(rng.choice("abcdefghijklmnopqrstuvwxyz0123456789") for _ in range(n))


cases = []
# long lines (several thousand characters) mixed with short ones, some empty fields
lines = []
for i in range(40):
    nf = rng.choice([3, 5, 8, 300, 700])
    lines.append(",".join(word(12 if nf < 100 else 9) for _ in range(nf)))
cases.append(("long", ",", [1, 2, 3, 50, 64], "\n".join(lines) + "\n"))
# rows with more than 64 fields, empty fields everywhere
lines = []
for i in range(30):
    nf = rng.choice([1, 2, 63, 64, 65, 100, 150])
    lines.append(":".join(rng.choice(["", "", "x", word(4)]) for _ in range(nf)))
cases.append(("wide", ":", [64, 1, 63, 2, 65 - 1], "\n".join(lines) + "\n"))
# no trailing newline on the last line, a 5000-character last line
last = "\t".join(word(20) for _ in range(500))
cases.append(("nonl", "\t", [2, 1], "a\tb\n\tc\n\n" + last))

for name, delim, sel, text in cases:
    with open(os.path.join(out, name + ".in"), "w") as f:
        f.write(text)
    with open(os.path.join(out, name + ".args"), "w") as f:
        f.write("%s\n%s\n" % (delim, ",".join(map(str, sel))))
    with open(os.path.join(out, name + ".out"), "w") as f:
        f.write(ref(text, delim, sel))
