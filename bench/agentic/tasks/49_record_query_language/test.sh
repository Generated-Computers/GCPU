#!/bin/bash
# hidden grader: visible tests + hidden query-language tests (semantics, precedence, errors, CLI)
set -e
cd /workspace
python3 -m unittest discover -s tests -q
python3 -m unittest discover -s __grade__ -q
