#!/bin/bash
# hidden grader: CSV importer is an exact-cents, order-independent, idempotent upsert with versioning and line-numbered skips
cd /workspace
fail() { echo "FAIL: $*"; exit 1; }
out=$(python3 -m unittest discover -s tests -q 2>&1) || { echo "$out" | tail -30; fail "visible tests fail"; }
out=$(python3 -m unittest discover -s __grade__ -q 2>&1) || { echo "$out" | tail -50; fail "hidden importer tests fail"; }
echo ok
