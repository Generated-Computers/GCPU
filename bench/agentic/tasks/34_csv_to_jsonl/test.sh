#!/bin/bash
# hidden grader: products.jsonl must hold the CSV rows with the requested types, in order; the CSV is unchanged
cd /workspace
G=/workspace/__grade__
[ -f data/products.jsonl ] || { echo "FAIL: data/products.jsonl missing"; exit 1; }
[ -f data/products.csv ] || { echo "FAIL: data/products.csv was removed"; exit 1; }
cmp -s data/products.csv $G/products.orig.csv || { echo "FAIL: data/products.csv was modified"; exit 1; }
python3 $G/check_jsonl.py $G/expected.jsonl data/products.jsonl || exit 1
echo PASS
