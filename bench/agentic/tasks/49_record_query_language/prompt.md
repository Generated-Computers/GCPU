`--eq` is too limited for what we need, so please add a small query language to `recq`: a new module `recq/query.py` with `compile_query(text)`, which returns a predicate (`record -> bool`) and raises `QueryError` (defined in that module, a subclass of `ValueError`) for an invalid query, plus a CLI option `--where EXPR`. `--where` is applied together with any `--eq` filters (a record must pass all of them), before sorting and `--limit`; an invalid query prints `error: <message>` to stderr and exits with status 2, like the other usage errors.

Syntax:
- A comparison is `FIELD OP VALUE`. FIELD is a name like `age` or a dotted path like `address.city` (each segment starts with a letter or `_`, followed by letters, digits or `_`). OP is one of `=`, `!=`, `<`, `<=`, `>`, `>=`, `~`. Whitespace between tokens is optional (`age>=30` works).
- VALUE is a quoted string (`'...'` or `"..."`; inside it a backslash escapes the next character, e.g. `'Ken O\'Brien'`), or a bare word: a run of letters, digits and the characters `_ . @ : / + -`. A bare word that matches `-?\d+(\.\d+)?` is a number (an int, or a float if it has a fraction); the bare words `true`, `false` and `null` are the JSON values; any other bare word is a string (`admin`, `2024-01-05`, `ken@example.com`).
- Comparisons are combined with `not`, `and`, `or` and parentheses. Precedence: `not` binds tightest, then `and`, then `or`. The keywords are case-insensitive (`AND` works too) and can't be used as a field name or bare value.

Semantics:
- If the record doesn't have the field (see `recq.fields.get_field`), every comparison on it is false, including `!=` (so `age != 5` is false for a record without `age`, while `not age = 5` is true).
- `=` is true only if both values are of the same kind and equal. The kinds are: numbers (int or float, but not bool; `41 = 41.0` is true), strings (case-sensitive), booleans, and null. Lists and objects are never equal to a value. For a record that has the field, `!=` is exactly the negation of `=`.
- `<`, `<=`, `>`, `>=` are true only if both sides are numbers or both are strings (compared like Python compares them); otherwise false.
- `~` is true only if both sides are strings and the field contains the value, case-insensitively (compare with `str.casefold()`).

Errors (the `QueryError` message; positions are 0-based character offsets into the query). The whole query is tokenized first, so the first two kinds are reported even when a grammar error comes earlier in the query:
- `unexpected character 'C' at position N` for a character that can't start a token (e.g. `$`, or a `!` that isn't followed by `=`);
- `unterminated string at position N`, where N is the position of the opening quote;
- `unexpected token 'TEXT' at position N` for the first token that doesn't fit the grammar (TEXT exactly as written in the query, quotes included for a quoted string);
- `unexpected end of query` when the query ends too early (this includes an empty query).

For example `python3 -m recq data/users.jsonl --where "(role = dev or role = admin) and age > 50" --fields id,name` prints Grace Hopper and Dennis Ritchie.
