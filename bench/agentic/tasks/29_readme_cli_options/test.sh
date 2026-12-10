#!/bin/bash
# hidden grader: README Options table documents every argparse option with the right flags and defaults
set -e
cd /workspace
python3 -m unittest discover -s tests -q
python3 -m unittest discover -s __grade__ -q
