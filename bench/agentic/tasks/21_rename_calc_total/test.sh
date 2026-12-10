#!/bin/bash
# hidden grader: calc_total renamed to compute_total everywhere; deprecated alias kept only in pricing.py/__init__.py
set -e
cd /workspace
bad=$(grep -rlI --exclude-dir=__grade__ 'calc_total' . | grep -v -x -e './shopcart/pricing.py' -e './shopcart/__init__.py' || true)
if [ -n "$bad" ]; then
    echo "calc_total is still mentioned in:"; echo "$bad"; exit 1
fi
grep -q 'compute_total' README.md || { echo "README.md does not document compute_total"; exit 1; }
grep -q 'compute_total' docs/api.md || { echo "docs/api.md does not document compute_total"; exit 1; }
python3 -m unittest discover -s tests -q
python3 -m unittest discover -s __grade__ -q
