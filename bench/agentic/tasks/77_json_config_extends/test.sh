#!/bin/bash
# hidden grader: svcconf load_config follows README rules (extends paths/order, deep merge, null, env coercion,
# cycles vs diamonds, fresh results); CLI works from another directory; visible tests pass
cd /workspace
fail() { echo "FAIL: $*"; exit 1; }
out=$(cd /tmp && PYTHONPATH=/workspace python3 -m svcconf /workspace/configs/prod-eu.json --get db.host 2>&1) \
    || fail "python -m svcconf from another directory failed: $out"
[ "$out" = '"db.eu.internal"' ] || fail "python -m svcconf configs/prod-eu.json --get db.host printed $out"
out=$(SVC__DB__PORT=6000 python3 -m svcconf configs/local/dev.json 2>&1) || fail "python -m svcconf dev.json failed: $out"
[ "$(echo "$out" | jq -c '[.db.port, .db.name, (.db | has("pool")), .service.debug]' 2>&1)" = '[6000,"orders_dev",false,true]' ] \
    || fail "python -m svcconf configs/local/dev.json gave: $out"
python3 -m unittest discover -s tests -q 2>&1 | tail -15; [ "${PIPESTATUS[0]}" = 0 ] || fail "visible tests fail"
python3 -m unittest discover -s __grade__ -q 2>&1 | tail -40; [ "${PIPESTATUS[0]}" = 0 ] || fail "hidden tests fail"
echo ok
