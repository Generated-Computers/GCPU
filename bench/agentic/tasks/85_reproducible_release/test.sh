#!/bin/bash
# hidden grader: run scripts/release.sh, check archive + manifest, re-run after touching/chmodding app/ (must be
# byte-identical), then run it on another app/ + VERSION + .releaseignore
cd /workspace
G=/workspace/__grade__
[ -f scripts/release.sh ] || { echo "FAIL: scripts/release.sh missing"; exit 1; }
python3 $G/check_release.py snapshot app /tmp/app_before.json
bash scripts/release.sh > /tmp/out1 2>&1 || { echo "FAIL: release.sh exited non-zero"; tail -20 /tmp/out1; exit 1; }
python3 $G/check_release.py verify 1.4.2 $G/expected1.sha256 app "first run" || exit 1
python3 $G/check_release.py snapshot app /tmp/app_after.json
cmp -s /tmp/app_before.json /tmp/app_after.json || { echo "FAIL: release.sh modified files in app/"; exit 1; }
cp dist/app-1.4.2.tar.gz /tmp/run1.tar.gz; cp dist/app-1.4.2.sha256 /tmp/run1.sha256
sleep 1.2
find app -exec touch -d '2031-05-06 07:08:09' {} +
chmod 600 app/main.py; chmod 755 app/core/engine.py "app/data/default config.json"; chmod 700 app/data
touch -d '2019-01-02 03:04:05' app/core/rules.py
bash scripts/release.sh > /tmp/out2 2>&1 || { echo "FAIL: second run exited non-zero"; tail -20 /tmp/out2; exit 1; }
cmp -s /tmp/run1.tar.gz dist/app-1.4.2.tar.gz || { echo "FAIL: not reproducible: the .tar.gz changed after only timestamps/permissions in app/ changed"; exit 1; }
cmp -s /tmp/run1.sha256 dist/app-1.4.2.sha256 || { echo "FAIL: the .sha256 manifest changed on the second run"; exit 1; }
chmod 755 app/data
# another release: different app/, VERSION (no trailing newline) and .releaseignore
mv app /tmp/app.orig && mv VERSION /tmp/VERSION.orig && mv .releaseignore /tmp/releaseignore.orig
cp -r $G/app2 app && cp $G/VERSION2 VERSION && cp $G/releaseignore2 .releaseignore
bash scripts/release.sh > /tmp/out3 2>&1
rc=$?
python3 $G/check_release.py verify 2.0.0-rc1 $G/expected2.sha256 app "another app/ + VERSION + .releaseignore"
rc2=$?
rm -rf app && mv /tmp/app.orig app && mv /tmp/VERSION.orig VERSION && mv /tmp/releaseignore.orig .releaseignore
[ $rc -eq 0 ] || { echo "FAIL: release.sh exited non-zero on another app/"; tail -20 /tmp/out3; exit 1; }
[ $rc2 -eq 0 ] || exit 1
echo PASS
