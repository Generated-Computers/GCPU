Please add three transforms to textpipe, registered like the built-in ones so that they show up in `--list` and work both in `textpipe.run()` and on the command line:

- `slugify`: works line by line (line endings are kept): lowercase the line, replace every run of characters that are not ASCII letters or digits with a single `-`, and strip leading/trailing `-`. For example `"  Hello, World! 2 "` becomes `"hello-world-2"`.
- `truncate:N` or `truncate:N:SUFFIX` (default SUFFIX is `...`; `truncate:N:` means an empty suffix): a line whose content (without its line ending) is longer than N characters is cut to exactly N characters, namely its first N - len(SUFFIX) characters followed by SUFFIX. Other lines are unchanged. N must be an integer greater than len(SUFFIX); otherwise raise `TransformError("truncate: bad length " + repr(N))` with N as given in the spec, e.g. `truncate: bad length 'abc'`.
- `uniq`: drop every line whose content (ignoring the line ending) equals the content of the line directly before it.

Please also add them to the table in the README.
