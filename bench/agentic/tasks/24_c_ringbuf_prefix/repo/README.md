# ringbuf

A fixed-capacity FIFO ring buffer of `int`s in plain C99.

```c
#include "rb.h"

rb_t rb;
if (rb_init(&rb, 8) != RB_OK) { /* out of memory or bad capacity */ }
rb_push(&rb, 42);
int v;
if (rb_pop(&rb, &v) == RB_OK) printf("%d\n", v);
rb_free(&rb);
```

| Function | Returns |
|----------|---------|
| `rb_init(rb, cap)` | `RB_OK`, or `RB_EINVAL` if `cap` is 0 or larger than `RB_MAX_CAPACITY`, `RB_ENOMEM` |
| `rb_push(rb, value)` | `RB_OK`, or `RB_EFULL` when the buffer is full |
| `rb_pop(rb, &out)` | `RB_OK`, or `RB_EEMPTY` when the buffer is empty |
| `rb_peek(rb, &out)` | like `rb_pop` but leaves the element in place |
| `rb_count(rb)` | number of stored elements |
| `rb_is_full(rb)`, `rb_is_empty(rb)` | 0 or 1 |
| `rb_free(rb)` | releases the storage |

Layout: `include/rb.h` (API), `src/rb.c` (implementation), `src/demo.c` (demo
program), `tests/test_rb.c` (unit tests).

Build the demo with `make` (binary `build/demo`) and run the tests with `make test`.
