import os


def make_tree(root, paths):
    """Create files (and their parent directories) below root; names ending in '/' are created as directories."""
    for rel in paths:
        p = os.path.join(root, *rel.rstrip("/").split("/"))
        if rel.endswith("/"):
            os.makedirs(p, exist_ok=True)
            continue
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write("x")


SAMPLE = [
    "main.py",
    "main.pyc",
    "notes.txt~",
    "pkg/__init__.py",
    "pkg/util.py",
    "pkg/util.pyc",
    "pkg/__pycache__/util.cpython-38.pyc",
    "build/lib/pkg/util.py",
    "src/fast.c",
    "src/fast.o",
    "docs/",
]
