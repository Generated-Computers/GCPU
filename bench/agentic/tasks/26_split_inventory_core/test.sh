#!/bin/bash
# hidden grader: core.py split into models.py + queries.py, core.py is a pure re-export shim, no internal core imports
set -e
cd /workspace
test -f invent/models.py || { echo "invent/models.py missing"; exit 1; }
test -f invent/queries.py || { echo "invent/queries.py missing"; exit 1; }
bad=$(grep -nE 'from +\.core\b|from +invent\.core\b|import +invent\.core\b|from +(\.|invent) +import +.*\bcore\b' $(ls invent/*.py | grep -v '^invent/core\.py$') || true)
if [ -n "$bad" ]; then echo "package modules still import invent.core:"; echo "$bad"; exit 1; fi
for m in invent.models invent.queries invent.core invent; do
    python3 -c "import $m" || { echo "import $m failed in a fresh interpreter"; exit 1; }
done
python3 -c "import invent.queries as q, invent.models as m; inv = m.Inventory([m.Item('a', 'A', 100, 1)]); assert q.total_value(inv) == 100; assert inv.report() == '1 items, value \$1.00, low stock: A', inv.report()"
python3 -m unittest discover -s tests -q
python3 -m unittest discover -s __grade__ -q
