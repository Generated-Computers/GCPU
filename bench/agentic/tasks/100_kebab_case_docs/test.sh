#!/bin/bash
# hidden grader: docs/ renamed to kebab-case, every link/image/nav entry still resolves to the same page
# (anchors kept, other text and fenced examples unchanged), renames.csv exact
cd /workspace
[ -f renames.csv ] || { echo "FAIL: renames.csv missing"; exit 1; }
python3 __grade__/check_docs.py || exit 1
echo PASS
