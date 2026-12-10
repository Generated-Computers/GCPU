#!/bin/bash
# hidden grader: visible tests + hidden export tests + README documents the command
set -e
cd /workspace
python3 -m unittest discover -s tests -q
python3 -m unittest discover -s __grade__ -q
grep -q "export" README.md || { echo "FAIL: README does not document export"; exit 1; }
