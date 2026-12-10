# todo

A small to-do list kept in a JSON file.

```
python3 -m todo [--file todo.json] add "Buy milk" [-p 1|2|3] [--due YYYY-MM-DD] [--tag TAG ...]
python3 -m todo [--file todo.json] done ID
python3 -m todo [--file todo.json] rm ID
python3 -m todo [--file todo.json] list [--open|--done] [--tag TAG ...] [--sort id|priority|due|title] [--reverse]
```

`list` prints one task per line, ordered by id:

```
[ ] 1 (p2) Buy milk due:2024-05-03 #home #errand
[x] 4 (p1) Fix bike #home
```

`--tag` may be repeated (all tags must match). `--sort due` lists tasks without a due date last. Ties are
ordered by id.

Priority 1 is the most urgent (default 2). If there is nothing to show, `list` prints `(no tasks)`.

Library: `todo.Store(path)` with `add()`, `get()`, `complete()`, `remove()` and `all()`; tasks are `todo.Task`
objects.

Run the tests with `python3 -m unittest discover -s tests`.
