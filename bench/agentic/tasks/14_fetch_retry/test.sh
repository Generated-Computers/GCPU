#!/bin/bash
# hidden grader: visible tests + hidden retry tests + README mentions the flags
set -e
cd /workspace
python3 -m unittest discover -s tests -q
python3 -m unittest discover -s __grade__ -q
grep -q -- "--retries" README.md
grep -q -- "--backoff" README.md
