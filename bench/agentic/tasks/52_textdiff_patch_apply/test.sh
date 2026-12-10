#!/bin/bash
# hidden grader: visible tests + hidden apply tests (random round trips, offsets, malformed patches, CLI)
set -e
cd /workspace
python3 -m unittest discover -s tests -q
python3 -m unittest discover -s __grade__ -q
