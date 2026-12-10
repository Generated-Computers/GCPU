#!/bin/bash
# hidden grader: visible tests + hidden import tests + README mentions import
set -e
cd /workspace
python3 -m unittest discover -s tests -q
python3 -m unittest discover -s __grade__ -q
grep -qi "import" README.md || { echo "FAIL: README does not document import"; exit 1; }
