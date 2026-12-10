#!/bin/bash
# hidden grader: visible tests + hidden include tests + README documents the directive
set -e
cd /workspace
python3 -m unittest discover -s tests -q
python3 -m unittest discover -s __grade__ -q
grep -q "@include" README.md
