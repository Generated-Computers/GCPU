Our `wcount` tool (prints the most frequent words of its input) gives wrong results on anything bigger than a toy input. For example `./build/wcount -n 8 tests/data/sample.txt` lists `the` three times with different counts, and the "distinct words" total in the last line is too high. Small inputs like `tests/data/small.txt` look fine.

There are two more problems with the hash table that I think are related:

- `make test` fails: `test_delete_keeps_others` in `tests/test_ht.c` shows that after deleting one key, `ht_get()` sometimes returns NULL for other keys that are definitely still in the table.
- `include/ht.h` says the table keeps its own copy of every key, but a teammate reports that keys put from a temporary buffer get corrupted once the buffer is reused.

Please find and fix the bugs in `src/ht.c` so the table behaves exactly as documented in `include/ht.h`. Don't change the public API in `ht.h`; `make` and `make test` must pass.
