# textdiff

Unified diffs for plain-text files, used by our config-review bot to show and store changes.

```
python3 -m textdiff diff OLD NEW [-U N]     # print a unified diff (exit 1 if the files differ, else 0)
python3 -m textdiff stat PATCH              # "2 hunks, +3 -2"
python3 -m textdiff apply FILE PATCH [--reverse] [--check]   # apply (or undo) a patch in place
```

`apply` verifies each hunk's context and removed lines; a hunk may be found up to 3 lines away from its stated
position (if the file has moved a bit). `--check` only reports whether the patch applies.

## Format

The output is the classic unified format (same as `diff -u`, without timestamps):

```
--- greeting_old.txt
+++ greeting_new.txt
@@ -1,4 +1,4 @@
-Hello,
+Hello there,
 this is the greeting file.
```

* A hunk header `@@ -OLD_START,OLD_COUNT +NEW_START,NEW_COUNT @@` gives 1-based line numbers; a count of 1 is
  omitted (`@@ -7 +7,2 @@`), and an empty range starts at the line before it (`@@ -0,0 +1,2 @@` adds two lines to
  an empty file; `@@ -3,0 +4,2 @@` inserts two lines after old line 3).
* Body lines start with ` ` (context, in both files), `-` (only in the old file) or `+` (only in the new file).
* `\ No newline at end of file` after a body line means that line has no trailing newline.

See `examples/` for a sample pair of files and their patch.

## Python API

* `unified_diff(old, new, old_name="a", new_name="b", context=3)` -> patch text (`""` if equal)
* `apply_patch(text, patch, reverse=False)` -> patched text; raises `PatchError`
* `diffstat(patch)` -> `Stat(hunks, added, removed)`
* `parse_hunk_header(line)` -> `HunkHeader(old_start, old_count, new_start, new_count)`
* `split_lines(text)` / `join_lines(lines)`: lines keep their `\n`
