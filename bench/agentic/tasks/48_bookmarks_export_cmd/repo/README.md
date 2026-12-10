# bm - a tiny bookmark manager

Bookmarks live in a JSON file (`--db FILE`, default `$BM_DB` or `bookmarks.json`).

```
python3 -m bmlib add https://docs.python.org/3/ --title "Python docs" --tag python --tag docs
python3 -m bmlib list [--tag TAG]
python3 -m bmlib tag ID TAG
python3 -m bmlib untag ID TAG
python3 -m bmlib rm ID
```

* Ids are assigned in increasing order and never reused.
* Tags are lowercase words made of `a-z`, `0-9` and `-`; `--tag Python` is stored as `python`.
  Tags given on the command line are normalized the same way everywhere (so `--tag PYTHON` matches `python`).
* Errors are printed to stderr as `error: <message>` and the command exits with status 1.

## Data file

```json
{"next_id": 3, "bookmarks": [
  {"id": 1, "url": "https://docs.python.org/3/", "title": "Python docs", "tags": ["docs", "python"],
   "added": "2024-03-01"},
  ...]}
```

`tags` are kept sorted; `added` is the ISO date the bookmark was added.
