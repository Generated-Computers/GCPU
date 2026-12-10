# confini

A strict INI-style config parser with typed values.

```ini
# comment
[server]
host = example.org      ; inline comment
port = 8080
debug = no
motd = "Hello \"world\""
```

```python
import confini
cfg = confini.load("examples/app.ini")   # {"server": {"host": "example.org", "port": 8080, ...}}
```

```
python3 -m confini examples/app.ini              # whole config as JSON
python3 -m confini examples/app.ini --get server.port
```

Rules:

* `[section]` names use letters, digits, `_`, `.` and `-`; repeating a section merges into it.
* `key = value`; keys are identifiers. A later value for the same key replaces the earlier one.
* Values: `"quoted strings"` (escapes `\"`, `\\`, `\n`), booleans (`true/false/yes/no/on/off`), ints, floats;
  anything else is a plain string. Unquoted values may end in a ` #` or ` ;` comment.
* Every key must be inside a section.
* `@include "other.ini"` (quotes optional) merges another file at that point. Relative paths are resolved against
  the including file's directory; the current section is unchanged after the include. Missing files and include
  cycles raise `ConfigError`; including the same file twice without a cycle is fine.
* Errors raise `confini.ConfigError("<source>:<line>: <message>")`, where `<source>` is the path given to `load()`.

Run the tests with `python3 -m unittest discover -s tests`.
