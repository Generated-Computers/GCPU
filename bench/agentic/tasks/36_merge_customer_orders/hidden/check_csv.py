"""compare reports/customer_totals.csv with the expected rows (parsed as CSV, so quoting style does not matter)"""
import csv
import sys

exp = list(csv.reader(open(sys.argv[1], encoding="utf-8", newline="")))
got = [r for r in csv.reader(open(sys.argv[2], encoding="utf-8", newline="")) if r]
got = [[c.strip() for c in r] for r in got]
if got != exp:
    print("FAIL: %s differs from the expected rows" % sys.argv[2])
    if len(got) != len(exp):
        print("  expected %d rows (incl. header), got %d" % (len(exp), len(got)))
    for i, (e, g) in enumerate(zip(exp, got)):
        if e != g:
            print("  first difference at row %d:\n   expected %s\n   got      %s" % (i + 1, e, g))
            break
    sys.exit(1)
