#!/bin/bash
# hidden grader: visible tests + hidden resolver tests (fixed cases, random indexes vs the documented search, CLI)
set -e
cd /workspace
python3 -m unittest discover -s tests -q
python3 -m unittest discover -s __grade__ -q
