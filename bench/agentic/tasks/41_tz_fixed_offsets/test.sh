#!/bin/bash
# hidden grader: visible tests + hidden tests of negative offsets, conversion, agenda day filter and CLI
set -e
cd /workspace
python3 -m unittest discover -s tests -q
python3 -m unittest discover -s __grade__ -q
