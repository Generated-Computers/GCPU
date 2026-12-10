#!/bin/bash
# hidden grader: shared reportgen/formatting.py used by all exporters, private copies removed, behaviour unified
set -e
cd /workspace
test -f reportgen/formatting.py || { echo "reportgen/formatting.py missing"; exit 1; }
python3 -m unittest discover -s tests -q
python3 -m unittest discover -s __grade__ -q
