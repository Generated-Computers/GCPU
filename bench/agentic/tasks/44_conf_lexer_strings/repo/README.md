# confl

A small configuration language for our services, and its loader.

```python
import confl
cfg = confl.load("examples/app.conf")      # -> dict
cfg = confl.loads(text)
text = confl.dumps(cfg)                     # loads(dumps(cfg)) == cfg
```

`python3 -m confl FILE` prints the parsed file as JSON (`indent=2`, sorted keys). On an error it prints
`FILE: line L, col C: <what>` to stderr and exits with status 1.

## Syntax

```
# a comment
name = "web"                  # double-quoted string, with escapes
pattern = '^\d+$'             # single-quoted string: raw, no escapes
port = 8080
ratio = 0.75
debug = false
tags = ["a", "b",
        "c",]                 # lists may span lines; trailing comma allowed
motd = """
Multi-line text.
"""

[database]
host = "db.local"
```

* `#` starts a comment that runs to the end of the line, **except inside a string** (any kind of string),
  where it is an ordinary character.
* Double-quoted strings support exactly the escapes `\\`, `\"`, `\n` and `\t`; any other backslash sequence is
  an error (`bad escape`). They must end on the line where they start.
* Single-quoted strings are raw (a backslash is an ordinary character), cannot contain `'` and must end on the
  line where they start.
* Triple-quoted strings `"""..."""` may span several lines and are raw. A newline directly after the opening
  `"""` is not part of the value.
* Keys match `[A-Za-z_][A-Za-z0-9_-]*`. Keys before the first `[section]` header go into the top-level dict;
  keys after a header go into a nested dict under the section name. Duplicate keys or sections are errors.
* Values: strings, integers, floats, `true` / `false` and lists of values. One `key = value` per line.

## Errors

Every error raises `confl.ConfError` (attributes `line`, `col`, `msg`; `str()` is `line L, col C: msg`).
`line` and `col` are 1-based positions in the original text (a tab counts as one column) of the offending
token or character; for an unterminated string they point at its opening quote.
