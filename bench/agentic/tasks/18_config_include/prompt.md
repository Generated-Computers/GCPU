Please add an include directive to confini. In a file read with `confini.load()`, a line `@include "path"` (or `@include path` without quotes) pulls in another config file at that point:

- A relative path is resolved against the directory of the file containing the directive (not the current working directory); absolute paths are used as is.
- The included file is parsed with the usual rules and merged as if its contents stood at the position of the directive, so the later definition wins: keys after the directive override included ones and vice versa, and sections merge as usual.
- An include does not change the current section of the including file: keys after the directive still belong to the section that was active before it. The included file starts without a current section (a key before its first section header is the usual "key outside of a section" error).
- Errors inside an included file are reported as usual with that file's path and line number.
- A missing file raises `ConfigError("<source>:<line>: cannot include '<path as written>': file not found")`, where `<source>:<line>` is the location of the directive (e.g. `conf/main.ini:3: cannot include 'extra.ini': file not found`).
- A file that includes itself directly or indirectly raises `ConfigError("include cycle: main.ini -> a.ini -> b.ini -> a.ini")`, i.e. the include chain from the file given to `load()` down to the repeated file, as base names joined by ` -> `. Including the same file more than once without a cycle (e.g. two files that both include `common.ini`) is fine.

Please also document the directive in the README.
