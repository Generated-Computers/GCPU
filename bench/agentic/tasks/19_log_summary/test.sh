#!/bin/bash
# hidden grader: visible tests, RESULTS.md content, and the script's output must match the expected summary
set -e
cd /workspace
python3 -m unittest discover -s tests -q
test -f RESULTS.md
test -f scripts/summarize.py
python3 scripts/summarize.py > __grade__/script_out.md
python3 __grade__/check_results.py __grade__/expected.md RESULTS.md __grade__/script_out.md
