#!/bin/bash
# hidden grader: consistent 2.4.0 version bump + Keep-a-Changelog release section and links
set -e
cd /workspace
bad=$(grep -rlIF --exclude-dir=__grade__ '2.3.1' . | grep -v -x './CHANGELOG.md' || true)
if [ -n "$bad" ]; then echo "2.3.1 still appears outside CHANGELOG.md:"; echo "$bad"; exit 1; fi
python3 -m unittest discover -s tests -q
python3 -m unittest discover -s __grade__ -q
