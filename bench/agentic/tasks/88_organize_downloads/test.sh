#!/bin/bash
# hidden grader: exact resulting tree (paths + contents) under the managed folders, README untouched, organize-log.csv rows
cd /workspace
python3 __grade__/check_tree.py || exit 1
echo PASS
