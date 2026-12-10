#!/bin/bash
# hidden grader: hidden tests per issue, visible suite, CHANGELOG entries, and the agent's regression tests
# must catch each bug (run against the reference package with that one bug put back)
cd /workspace
G=/workspace/__grade__
python3 -m unittest discover -s $G -p 'test_hidden*.py' -q 2>&1 | tail -30
[ ${PIPESTATUS[0]} -eq 0 ] || { echo "FAIL: hidden issue tests"; exit 1; }
python3 -m unittest discover -s tests -q > /tmp/vis.out 2>&1 || { tail -30 /tmp/vis.out; echo "FAIL: visible test suite"; exit 1; }
python3 $G/check_changelog.py || exit 1
for v in 12 15 18; do
    M=/tmp/mut$v
    rm -rf $M && mkdir -p $M
    for f in /workspace/* /workspace/.[!.]*; do
        [ -e "$f" ] || continue
        case "$(basename "$f")" in __grade__|invoicer) ;; *) cp -r "$f" $M/ ;; esac
    done
    cp -r $G/ref/invoicer $M/invoicer
    case $v in
        12) cp $G/orig/money.py $G/orig/parser.py $M/invoicer/ ;;
        15) cp $G/orig/tax.py $M/invoicer/ ;;
        18) cp $G/orig/render/markdown.py $M/invoicer/render/ ;;
    esac
    if (cd $M && timeout 60 python3 -m unittest discover -s tests -q > /tmp/mut$v.out 2>&1); then
        echo "FAIL: the tests in tests/ still pass when the bug of issue #$v is put back (no regression test for #$v?)"
        exit 1
    fi
done
echo PASS
