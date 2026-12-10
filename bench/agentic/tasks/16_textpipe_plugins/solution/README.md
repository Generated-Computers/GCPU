# textpipe

Apply a chain of text transforms to a file (or stdin).

```
python3 -m textpipe -t lower -t strip -t "replace:foo:bar" notes.txt
python3 -m textpipe --list
```

A transform spec is `NAME` or `NAME:ARG1:ARG2...`. Built-in transforms:

| name | args | effect |
| --- | --- | --- |
| `upper` / `lower` | | change case |
| `strip` | | remove trailing whitespace from every line |
| `squeeze` | | collapse runs of blank lines into one blank line |
| `replace` | `OLD:NEW` | replace every occurrence of OLD by NEW |
| `head` | `N` | keep the first N lines |
| `slugify` | | lowercase every line, runs of non-alphanumerics become `-` |
| `truncate` | `N[:SUFFIX]` | cut lines longer than N characters to N, ending in SUFFIX (default `...`) |
| `uniq` | | drop lines equal to the line before them |

Transforms are plain functions `fn(text, *args) -> text` registered with `@register(name, min_args, max_args)` from
`textpipe.registry`; bad specs raise `TransformError`, which the CLI reports as `textpipe: <message>` (exit 2).

Library use: `textpipe.run(text, ["lower", "head:3"])`.

Run the tests with `python3 -m unittest discover -s tests`.
