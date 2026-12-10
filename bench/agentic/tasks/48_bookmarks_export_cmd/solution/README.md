# bm - a tiny bookmark manager

Bookmarks live in a JSON file (`--db FILE`, default `$BM_DB` or `bookmarks.json`).

```
python3 -m bmlib add https://docs.python.org/3/ --title "Python docs" --tag python --tag docs
python3 -m bmlib list [--tag TAG]
python3 -m bmlib tag ID TAG
python3 -m bmlib untag ID TAG
python3 -m bmlib rm ID
python3 -m bmlib export [--format json|csv|md] [--tag TAG] [-o FILE]
```

`export` writes all bookmarks (or those with `--tag TAG`) ordered by id, as JSON (default: an array of
`{id, url, title, tags, added}` objects), CSV (`id,url,title,tags,added`, tags joined with `;`) or Markdown
(`- [title](url) #tag ...` under a `# Bookmarks` heading). With `-o FILE` the export goes to FILE and the command
prints `exported N bookmarks to FILE`. Exporting a tag no bookmark has is an error.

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
