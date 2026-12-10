#!/bin/bash
# hidden grader: Client.fetch_all -> list_items, page_size -> batch_size everywhere, deprecation shims that warn
# exactly once with the specified messages at the caller's line, TypeError for both names
cd /workspace
fail() { echo "FAIL: $*"; exit 1; }
bad=$(grep -rnIE --exclude-dir=__grade__ 'fetch_all|page_size|page-size' . \
      | grep -v -e '^\./pagerkit/client\.py:' -e '^\./tests/test_deprecated\.py:' || true)
[ -z "$bad" ] || fail "old names are still mentioned outside pagerkit/client.py: $bad"
grep -q 'list_items' docs/usage.md || fail "docs/usage.md does not document list_items"
grep -q 'batch-size' docs/usage.md || fail "docs/usage.md does not document --batch-size"
grep -q 'list_items' README.md || fail "README.md does not use list_items"
python3 -m unittest discover -s tests -q || fail "the repo's tests fail"
python3 -m unittest discover -s __grade__ -q || fail "hidden tests fail"
echo ok
