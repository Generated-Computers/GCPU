#!/bin/bash
# hidden grader: keyword-only with_retry signature + backoff, all call sites (code, tests, README) updated
set -e
cd /workspace
grep -q 'backoff' README.md || { echo "README.md does not document backoff"; exit 1; }
python3 -m unittest discover -s tests -q
python3 -m unittest discover -s __grade__ -q
