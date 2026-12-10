#!/bin/bash
# hidden grader: visible tests + hidden dry-run tests
set -e
cd /workspace
python3 -m unittest discover -s tests -q
python3 -m unittest discover -s __grade__ -q
grep -q -- "--dry-run" README.md
