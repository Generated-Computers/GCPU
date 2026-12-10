"""Reference wrapln: python3 ref_wrap.py WIDTH PREFIX < in > out"""
import sys


def wrap(text, width, prefix):
    paras, cur = [], []
    for line in text.split("\n"):
        if line.strip():
            cur += line.split()
        elif cur:
            paras.append(cur)
            cur = []
    if cur:
        paras.append(cur)
    out = []
    for words in paras:
        lines, line = [], None
        for w in words:
            if line is None:
                line = prefix + w
            elif len(line) + 1 + len(w) <= width:
                line += " " + w
            else:
                lines.append(line)
                line = prefix + w
        lines.append(line)
        out.append("".join(l + "\n" for l in lines))
    return "\n".join(out)


if __name__ == "__main__":
    sys.stdout.write(wrap(sys.stdin.read(), int(sys.argv[1]), sys.argv[2]))
