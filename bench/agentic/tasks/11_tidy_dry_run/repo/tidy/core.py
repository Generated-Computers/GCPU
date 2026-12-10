"""Find and remove build/editor junk below a directory."""
import fnmatch
import os
import shutil

DEFAULT_PATTERNS = ("*.pyc", "*.pyo", "*.o", "*~", ".DS_Store")
DEFAULT_DIRS = ("__pycache__", ".pytest_cache", "build")


def _rel(rel_dir, name):
    if rel_dir == ".":
        return name
    return rel_dir.replace(os.sep, "/") + "/" + name


def find_junk(root, patterns=DEFAULT_PATTERNS, dirs=DEFAULT_DIRS):
    """Return the sorted relative paths ('/' separated) of junk files and directories below root.

    A directory whose name is in `dirs` is reported once and not descended into."""
    found = []
    for d, subdirs, files in os.walk(root):
        rel_dir = os.path.relpath(d, root)
        keep = []
        for s in sorted(subdirs):
            if s in dirs:
                found.append(_rel(rel_dir, s))
            else:
                keep.append(s)
        subdirs[:] = keep
        for f in files:
            if any(fnmatch.fnmatch(f, p) for p in patterns):
                found.append(_rel(rel_dir, f))
    return sorted(found)


def remove_paths(root, relpaths):
    """Delete the given relative paths below root. Returns how many were removed."""
    n = 0
    for rel in relpaths:
        p = os.path.join(root, *rel.split("/"))
        if os.path.isdir(p) and not os.path.islink(p):
            shutil.rmtree(p)
        elif os.path.lexists(p):
            os.remove(p)
        else:
            continue
        n += 1
    return n
