#!/usr/bin/env python3
"""bundle_packages.py: build an augmented GPU /usr tree with pure-Python packages
(pytest, PyYAML, Jinja2, MarkupSafe, packaging, attrs, click, tabulate, typing_extensions, ...)
for native nvptx64 CPython 3.12 (zero CPU emulation).

Copies the base /usr directory into --out-usr (hard-linking unchanged files when on the same
filesystem) and installs pure-Python packages from --source-site-packages, stripping host
x86-64 .so shared libraries and __pycache__ so pure-Python implementations run directly in HBM.

Usage:
  python3 vm/native/bundle_packages.py \
      --base-usr /path/to/fsroot/usr \
      --source-site-packages /path/to/venv/lib/python3.11/site-packages \
      --out-usr /path/to/fsroot_pkgs/usr
"""
from __future__ import annotations
import argparse
import os
import shutil

DEFAULT_PACKAGES = [
    "packaging", "yaml", "_yaml", "jinja2", "markupsafe", "attrs", "attr",
    "click", "tabulate", "typing_extensions.py",
]


def _copy_pure_py(src: str, dst: str) -> int:
    """Copy a file or package directory, excluding host binary .so/.pyd and __pycache__."""
    copied = 0
    if os.path.isfile(src):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        return 1
    for root, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d != "__pycache__" and d != "tests"]
        rel = os.path.relpath(root, src)
        out_dir = dst if rel == "." else os.path.join(dst, rel)
        os.makedirs(out_dir, exist_ok=True)
        for fn in files:
            if fn.endswith((".so", ".pyd", ".pyc", ".pyo", ".c", ".h")):
                continue
            shutil.copy2(os.path.join(root, fn), os.path.join(out_dir, fn))
            copied += 1
    return copied


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-usr", required=True)
    ap.add_argument("--source-site-packages", required=True)
    ap.add_argument("--out-usr", required=True)
    ap.add_argument("--packages", default=",".join(DEFAULT_PACKAGES))
    a = ap.parse_args()

    if os.path.exists(a.out_usr):
        shutil.rmtree(a.out_usr)
    # Try fast hard-link copy on same filesystem, fallback to copytree
    try:
        shutil.copytree(a.base_usr, a.out_usr, copy_function=os.link)
    except OSError:
        shutil.copytree(a.base_usr, a.out_usr)

    dst_sp = os.path.join(a.out_usr, "lib", "python3.12", "site-packages")
    os.makedirs(dst_sp, exist_ok=True)

    # Also copy dist-info metadata for importlib.metadata (needed by pytest plugin discovery)
    pkgs = [p.strip() for p in a.packages.split(",") if p.strip()]
    total_files = 0
    installed = []
    for pkg in pkgs:
        src = os.path.join(a.source_site_packages, pkg)
        if not os.path.exists(src):
            continue
        dst = os.path.join(dst_sp, pkg)
        if os.path.exists(dst):
            if os.path.isdir(dst):
                shutil.rmtree(dst)
            else:
                os.unlink(dst)
        n = _copy_pure_py(src, dst)
        total_files += n
        installed.append(pkg)

    # Copy matching *.dist-info directories so importlib.metadata / pytest version checks succeed
    for entry in os.listdir(a.source_site_packages):
        if not entry.endswith(".dist-info"):
            continue
        low = entry.lower()
        if any(low.startswith(k) for k in ("pytest-", "pluggy-", "iniconfig-", "packaging-", "pygments-", "pyyaml-",
                                           "jinja2-", "markupsafe-", "attrs-", "click-", "tabulate-",
                                           "typing_extensions-")):
            total_files += _copy_pure_py(
                os.path.join(a.source_site_packages, entry),
                os.path.join(dst_sp, entry),
            )

    # Install lightweight GPU-native pytest runner (fits 64 KiB GPU stack, starts in milliseconds)
    here = os.path.dirname(os.path.abspath(__file__))
    gpu_pt = os.path.join(here, "gpu_pytest.py")
    if os.path.isfile(gpu_pt):
        pt_dir = os.path.join(dst_sp, "pytest")
        os.makedirs(pt_dir, exist_ok=True)
        shutil.copy2(gpu_pt, os.path.join(pt_dir, "__init__.py"))
        with open(os.path.join(pt_dir, "__main__.py"), "w", encoding="utf-8") as f:
            f.write("import pytest\nraise SystemExit(pytest.main())\n")
        installed.insert(0, "pytest(gpu-native)")
        total_files += 2

    print(f"Built GPU /usr overlay at {a.out_usr}: installed {len(installed)} packages ({', '.join(installed)}), {total_files} files")


if __name__ == "__main__":
    main()
