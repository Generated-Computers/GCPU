# pos-exports

The point-of-sale terminals in each store drop their daily sales exports into
`data/incoming/<month>/<store>.csv` (plus the occasional manual file, e.g. returns).
`scripts/collect.sh` merges them into one CSV for the finance spreadsheet:

    bash scripts/collect.sh data/incoming merged.csv

See the comment at the top of the script for the exact rules.
