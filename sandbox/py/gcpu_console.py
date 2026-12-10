#!/usr/bin/env python3
"""Launcher: python sandbox/py/gcpu_console.py [options] (see console/__main__.py)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from console.__main__ import main  # noqa: E402

sys.exit(main())
