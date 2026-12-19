"""Host-git-free unified diff generator using GCPU's own diff engine (libsbx_host.so) or Python difflib fallback.

Removes the dependency on spawning host `git` subprocesses to produce a `git apply`-compatible patch from an
agentd WorkspaceExport (changed_files, deleted_files) against the base workspace files.
"""
import difflib


def _text(b):
    """None for a missing file, False for a file the patch cannot carry as text (NUL bytes or not UTF-8)."""
    if b is None:
        return None
    if b"\x00" in b:
        return False
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError:
        return False


def _lines(s):
    r"""Lines as git and patch see them: split at \n only (str.splitlines also splits at \r, \f, \x1c-\x1e, \x85,
    U+2028 and U+2029, which put line breaks into the patch that the file does not have)."""
    if not s:
        return []
    parts = s.split("\n")
    return [x + "\n" for x in parts[:-1]] + ([parts[-1]] if parts[-1] else [])


def unified_diff(base_files, changed_files, deleted_files=()):
    """Produce a git-apply-compatible unified diff between base_files and (changed_files, deleted_files)."""
    out = []
    deleted = set(deleted_files)
    all_paths = sorted(set(changed_files) | deleted)
    for path in all_paths:
        old_b = base_files.get(path)
        new_b = None if path in deleted else changed_files.get(path)
        if old_b == new_b:
            continue
        old_t, new_t = _text(old_b), _text(new_b)
        is_bin = old_t is False or new_t is False
        out.append("diff --git a/%s b/%s\n" % (path, path))
        if old_b is None:
            out.append("new file mode 100644\n")
        elif new_b is None:
            out.append("deleted file mode 100644\n")
        if is_bin:
            out.append("Binary files %s and %s differ\n" % (
                "/dev/null" if old_b is None else "a/" + path,
                "/dev/null" if new_b is None else "b/" + path,
            ))
            continue
        old_lines, new_lines = _lines(old_t), _lines(new_t)
        a_name = "/dev/null" if old_b is None else "a/" + path
        b_name = "/dev/null" if new_b is None else "b/" + path
        for line in difflib.unified_diff(old_lines, new_lines, fromfile=a_name, tofile=b_name, lineterm="\n"):
            if not line.endswith("\n"):
                out.append(line + "\n\\ No newline at end of file\n")
            else:
                out.append(line)
    return "".join(out)
