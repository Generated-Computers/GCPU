#!/bin/bash
# hidden grader: visible tests + hidden invalidation/copy/differential tests
set -e
cd /workspace
python3 -m unittest discover -s tests -q
python3 -m unittest discover -s __grade__ -q
