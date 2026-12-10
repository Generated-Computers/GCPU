`todo list` always dumps every task by id, which gets unwieldy. Please add filtering and sorting:

1. A method `Store.query(status="all", tags=(), sort="id", reverse=False)` returning a list of `Task`s. `status` is `"all"`, `"open"` (not done) or `"done"`; `tags` keeps only tasks that have all of the given tags. `sort` is one of `"id"`, `"priority"` (1 first), `"due"` (earliest date first) or `"title"` (case-insensitive); ties are always broken by id. For `"due"`, tasks without a due date come after all dated tasks. `reverse=True` reverses the whole order, ties included, except that for `"due"` the tasks without a due date still come last (but among themselves also reversed, i.e. by descending id). An unknown status raises `ValueError("unknown status: <value>")` and an unknown sort key raises `ValueError("unknown sort key: <value>")`.
2. `todo list` gets the options `--open`, `--done`, `--tag TAG` (repeatable, all must match), `--sort {id,priority,due,title}` and `--reverse`, implemented with `Store.query`. The line format and the `(no tasks)` output for an empty result stay as they are.

Please update the README as well.
