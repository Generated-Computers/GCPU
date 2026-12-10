#!/bin/bash
# hidden grader: duplicates removed by the stated keep rule, nothing else touched, dedupe-report.csv exact
cd /workspace
python3 __grade__/check_dedupe.py || exit 1
echo PASS
