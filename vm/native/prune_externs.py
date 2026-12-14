"""Drop .extern declarations a PTX file never references (llvm-split leaves ~21k per part; nvlink's time grows
with them). usage: prune_externs.py IN.ptx OUT.ptx"""
import re
import sys

src = open(sys.argv[1]).read()
lines = src.split("\n")
ID = re.compile(r"[A-Za-z_$%][\w$]*")
# extern declarations: single-line variables, or multi-line .extern .func ... ; blocks
decl, i = [], 0
keep_lines = []
blocks = []   # (start, end, name)
while i < len(lines):
    l = lines[i]
    if l.startswith(".extern "):
        j = i
        while not lines[j].rstrip().endswith(";"):
            j += 1
        text = " ".join(lines[i:j + 1])
        if ".func" in text:
            m = re.search(r"\.func\s+(?:\([^)]*\)\s*)?([A-Za-z_$][\w$]*)", text)
        else:
            m = re.search(r"([A-Za-z_$][\w$]*)\s*(?:\[[^\]]*\])?\s*;", text)
        blocks.append((i, j, m.group(1) if m else None))
        i = j + 1
        continue
    i += 1
inblock = set()
for s, e, _ in blocks:
    inblock.update(range(s, e + 1))
used = set()
for n, l in enumerate(lines):
    if n not in inblock:
        used.update(ID.findall(l))
drop = set()
for s, e, name in blocks:
    if name and name not in used:
        drop.update(range(s, e + 1))
open(sys.argv[2], "w").write("\n".join(l for n, l in enumerate(lines) if n not in drop))
sys.stderr.write("%s: %d extern declarations, %d dropped\n" % (sys.argv[1].split("/")[-1], len(blocks), sum(1 for s, e, nm in blocks if s in drop)))
