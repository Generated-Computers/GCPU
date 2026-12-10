#!/bin/bash
# hidden grader: exact INI / JSON / compose-YAML contents after the 1.8.0 config update
set -e
cd /workspace
python3 -m unittest discover -s tests -q
python3 -m unittest discover -s __grade__ -q
