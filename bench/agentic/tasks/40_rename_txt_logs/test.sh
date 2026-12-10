#!/bin/bash
# hidden grader: *.txt under logs/ renamed to *.log (content kept), other files untouched, logs/index.txt lists them
cd /workspace
python3 __grade__/check_rename.py || exit 1
echo PASS
