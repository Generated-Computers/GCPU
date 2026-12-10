#!/bin/bash
# hidden grader: visible tests + hidden parse tests + exact CLI output (stdout and stderr) on the shipped export
# and on an edge-case file
set -e
cd /workspace
python3 -m unittest discover -s tests -q
python3 -m unittest discover -s __grade__ -q
