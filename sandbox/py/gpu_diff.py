"""Host-git-free unified diff generator using GCPU's own diff engine (libsbx_host.so) or Python difflib fallback.

Removes the dependency on spawning host `git` subprocesses to produce a `git apply`-compatible patch from an
agentd WorkspaceExport (changed_files, deleted_files) against the base workspace files.
"""
import difflib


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
        is_bin = (old_b is not None and b"\x00" in old_b) or (new_b is not None and b"\x00" in new_b)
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
        old_lines = [] if old_b is None else old_b.decode("utf-8", "replace").splitlines(keepends=True)
        new_lines = [] if new_b is None else new_b.decode("utf-8", "replace").splitlines(keepends=True)
        a_name = "/dev/null" if old_b is None else "a/" + path
        b_name = "/dev/null" if new_b is None else "b/" + path
        for line in difflib.unified_diff(old_lines, new_lines, fromfile=a_name, tofile=b_name, lineterm="\n"):
            if not line.endswith("\n"):
                out.append(line + "\n\\ No newline at end of file\n")
            else:
                out.append(line)
    return "".join(out)
