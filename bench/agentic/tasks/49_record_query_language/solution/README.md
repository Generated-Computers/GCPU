# recq - query JSON-lines records

```
python3 -m recq data/users.jsonl                           # all records as JSON lines
python3 -m recq data/users.jsonl --eq role=admin           # records whose field equals a string
python3 -m recq data/users.jsonl --sort age --limit 3 --fields id,name,age --format table
```

* Fields can be nested: `address.city` looks up `record["address"]["city"]`.
* `--eq FIELD=VALUE` keeps records whose field is the string VALUE (can be repeated; all must match).
* `--where EXPR` keeps records matching a query such as `(role = dev or role = admin) and age > 50`:
  comparisons `FIELD OP VALUE` (`= != < <= > >= ~`, `~` is a case-insensitive substring match) combined with
  `not`, `and`, `or` and parentheses. Values are numbers, quoted strings, bare words, `true`, `false`, `null`.
  A comparison on a missing field is always false. See `recq/query.py`.
* Records are filtered first, then sorted (`--sort`, records without the field go last), then limited.
* `--fields` selects the output fields (missing fields are output as `null` / empty).
* Errors are printed to stderr as `error: <message>`; bad usage or a bad query exits with status 2.
