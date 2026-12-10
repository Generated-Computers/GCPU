"""markdown link parsing shared by the grader (copied into hidden/) and the generator"""
import posixpath
import re
import urllib.parse

FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
INLINE = re.compile(r'(!?\[[^\]]*\]\()(<[^>]*>|[^)\s]*)((?:\s+"[^"]*")?\))')
REFDEF = re.compile(r"^(\s{0,3}\[[^\]]+\]:[ \t]+)(<[^>]*>|\S+)(.*)$")


def resolve(target, path):
    """(kind, ...) for a link target written in file `path` (repo-relative)"""
    t = target[1:-1] if target.startswith("<") and target.endswith(">") else target
    if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", t):
        return ("ext", t)
    p, _, frag = t.partition("#")
    if not p:
        return ("anchor", frag)
    full = posixpath.normpath(posixpath.join(posixpath.dirname(path), urllib.parse.unquote(p)))
    return ("file", full, frag)


def parse(text, path, rewrite=None):
    """skeleton (text with link targets replaced by \\0), [resolved targets], and the text rewritten by
    rewrite(target, path) -> new target string (if given). Fenced code blocks are plain text."""
    lines = text.replace("\r\n", "\n").rstrip("\n").split("\n")
    skel, links, out = [], [], []
    fence = None
    for ln in lines:
        m = FENCE.match(ln)
        if fence:
            skel.append(ln)
            out.append(ln)
            if m and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence):
                fence = None
            continue
        if m:
            fence = m.group(1)
            skel.append(ln)
            out.append(ln)
            continue
        m = REFDEF.match(ln)
        if m:
            links.append(resolve(m.group(2), path))
            skel.append(m.group(1) + "\0" + m.group(3))
            out.append(m.group(1) + (rewrite(m.group(2), path) if rewrite else m.group(2)) + m.group(3))
            continue
        acc = []

        def sub(mm, acc=acc):
            links.append(resolve(mm.group(2), path))
            acc.append(mm.group(1) + (rewrite(mm.group(2), path) if rewrite else mm.group(2)) + mm.group(3))
            return mm.group(1) + "\0" + mm.group(3)
        skel.append(INLINE.sub(sub, ln))
        it = iter(acc)
        out.append(INLINE.sub(lambda mm: next(it), ln))
    return "\n".join(skel), links, "\n".join(out) + "\n"
