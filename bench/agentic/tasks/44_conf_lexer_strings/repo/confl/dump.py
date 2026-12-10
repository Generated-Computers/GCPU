"""Writing confl text: loads(dumps(cfg)) == cfg for dicts of supported values."""
import re

KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*\Z")


def quote(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\t", "\\t") + '"'


def value_text(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return quote(v)
    if isinstance(v, list):
        return "[" + ", ".join(value_text(x) for x in v) + "]"
    raise TypeError("cannot dump %r" % (v,))


def _key(k):
    if not KEY_RE.match(k):
        raise ValueError("bad key %r" % k)
    return k


def dumps(cfg):
    lines = []
    sections = []
    for k in sorted(cfg):
        if isinstance(cfg[k], dict):
            sections.append(k)
        else:
            lines.append("%s = %s" % (_key(k), value_text(cfg[k])))
    for name in sections:
        if lines:
            lines.append("")
        lines.append("[%s]" % _key(name))
        for k in sorted(cfg[name]):
            lines.append("%s = %s" % (_key(k), value_text(cfg[name][k])))
    return "\n".join(lines) + "\n"
