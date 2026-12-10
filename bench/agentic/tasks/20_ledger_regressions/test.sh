#!/bin/bash
# hidden grader: pristine copies of the original tests + extra tests of the documented behaviour, then the visible suite
set -e
cd /workspace
python3 -m unittest discover -s __grade__ -q
python3 -m unittest discover -s tests -q
