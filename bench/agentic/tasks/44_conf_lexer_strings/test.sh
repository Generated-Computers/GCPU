#!/bin/bash
# hidden grader: visible tests + hidden tests (comments vs strings, escapes, positions after triple strings, CLI)
set -e
cd /workspace
python3 -m unittest discover -s tests -q
python3 -m unittest discover -s __grade__ -q
