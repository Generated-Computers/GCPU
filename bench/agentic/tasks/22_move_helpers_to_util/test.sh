#!/bin/bash
# hidden grader: helpers module moved to notesapp/util/text.py, every reference updated, no shim left
set -e
cd /workspace
if [ -e notesapp/helpers.py ]; then echo "notesapp/helpers.py still exists"; exit 1; fi
test -f notesapp/util/text.py || { echo "notesapp/util/text.py missing"; exit 1; }
test -f notesapp/util/__init__.py || { echo "notesapp/util/__init__.py missing"; exit 1; }
bad=$(grep -rnIE --exclude-dir=__grade__ 'notesapp[./]helpers|helpers\.py|import +helpers|from +\.helpers|helpers\.(slugify|truncate|parse_tags|format_date)' . || true)
if [ -n "$bad" ]; then echo "references to the old helpers module remain:"; echo "$bad"; exit 1; fi
grep -q 'notesapp/util/text.py\|notesapp\.util\.text' README.md || { echo "README.md does not mention the new module"; exit 1; }
grep -q 'notesapp/util/text.py\|notesapp\.util\.text' docs/architecture.md || { echo "docs/architecture.md does not mention the new module"; exit 1; }
python3 -m unittest discover -s tests -q
python3 -m unittest discover -s __grade__ -q
