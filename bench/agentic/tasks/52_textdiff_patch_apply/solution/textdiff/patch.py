"""Applying unified diffs (the inverse of diff.unified_diff)."""
from .errors import PatchError
from .hunks import parse_hunk_header
from .lines import split_lines

SHIFTS = (0, 1, -1, 2, -2, 3, -3)


class Hunk(object):
    def __init__(self, header):
        self.header = header
        self.old = []       # context and removed lines, in order
        self.new = []       # context and added lines, in order


def parse_patch(patch):
    """The hunks of a single-file unified diff (everything before the first hunk header is ignored)."""
    lines = split_lines(patch)
    i = 0
    while i < len(lines) and not lines[i].startswith("@@"):
        i += 1
    hunks = []
    while i < len(lines):
        if not lines[i].startswith("@@"):
            raise PatchError("malformed patch: unexpected line %r after hunk %d" % (lines[i].rstrip("\n"), len(hunks)))
        hunk = Hunk(parse_hunk_header(lines[i]))
        i += 1
        old_left, new_left = hunk.header.old_count, hunk.header.new_count
        last = None
        while old_left > 0 or new_left > 0 or (i < len(lines) and lines[i].startswith("\\")):
            if i >= len(lines):
                raise PatchError("malformed patch: hunk %d is truncated" % (len(hunks) + 1))
            line = lines[i]
            i += 1
            if line.startswith("\\"):
                if last is None:
                    raise PatchError("malformed patch: misplaced %r" % line.rstrip("\n"))
                for target in last:
                    target[-1] = target[-1][:-1]
                last = None
                continue
            tag, body = line[:1], line[1:]
            if not body.endswith("\n"):
                body += "\n"
            if tag == " ":
                old_left -= 1
                new_left -= 1
                hunk.old.append(body)
                hunk.new.append(body)
                last = (hunk.old, hunk.new)
            elif tag == "-":
                old_left -= 1
                hunk.old.append(body)
                last = (hunk.old,)
            elif tag == "+":
                new_left -= 1
                hunk.new.append(body)
                last = (hunk.new,)
            else:
                raise PatchError("malformed patch: unexpected line %r in hunk %d" % (line.rstrip("\n"), len(hunks) + 1))
            if old_left < 0 or new_left < 0:
                raise PatchError("malformed patch: hunk %d does not match its header" % (len(hunks) + 1))
        hunks.append(hunk)
    return hunks


def apply_patch(text, patch, reverse=False):
    """Apply a unified diff to `text` and return the new text (see README.md). Raises PatchError."""
    lines = split_lines(text)
    out = []
    pos = 0
    for k, hunk in enumerate(parse_patch(patch), 1):
        h = hunk.header
        old, new, start, count = hunk.old, hunk.new, h.old_start, h.old_count
        if reverse:
            old, new, start, count = hunk.new, hunk.old, h.new_start, h.new_count
        base = start if count == 0 else start - 1
        for shift in SHIFTS:
            p = base + shift
            if p >= pos and p + len(old) <= len(lines) and lines[p:p + len(old)] == old:
                break
        else:
            raise PatchError("hunk %d does not apply" % k)
        out.extend(lines[pos:p])
        out.extend(new)
        pos = p + len(old)
    out.extend(lines[pos:])
    return "".join(out)
