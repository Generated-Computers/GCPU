#!/bin/bash
# hidden grader: visible tests + hidden tests of the extended cron syntax, day rule, macros, errors, CLI
set -e
cd /workspace
python3 -m unittest discover -s tests -q
python3 -m unittest discover -s __grade__ -q
