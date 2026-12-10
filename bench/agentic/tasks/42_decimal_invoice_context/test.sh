#!/bin/bash
# hidden grader: visible tests + hidden tests (precision of large amounts, half-up tax, floats taken as written)
set -e
cd /workspace
python3 -m unittest discover -s tests -q
python3 -m unittest discover -s __grade__ -q
