#!/bin/bash
# hidden grader: settings.json paths inside the project are relative with forward slashes; everything else unchanged
cd /workspace
G=/workspace/__grade__
[ -f settings.json ] || { echo "FAIL: settings.json missing"; exit 1; }
python3 $G/check_settings.py $G/expected_settings.json settings.json || exit 1
echo PASS
