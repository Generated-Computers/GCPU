#!/bin/bash
# hidden grader: Jul 1 - Nov 30 2024 top customer is C010 with 2917 points, 5 gold customers; inputs unchanged
cd /workspace
sha256sum -c --quiet __grade__/manifest.sha256 >/dev/null 2>&1 || { echo "FAIL: data/ or loyalty/ was modified"; exit 1; }
python3 __grade__/check_answer.py || exit 1
echo PASS
