# ringbuf

A fixed-capacity FIFO ring buffer of `int`s in plain C99.

```c
#include "ringbuf.h"

ringbuf_t rb;
if (ringbuf_init(&rb, 8) != RINGBUF_OK) { /* out of memory or bad capacity */ }
ringbuf_push(&rb, 42);
int v;
if (ringbuf_pop(&rb, &v) == RINGBUF_OK) printf("%d\n", v);
ringbuf_free(&rb);
```

| Function | Returns |
|----------|---------|
| `ringbuf_init(rb, cap)` | `RINGBUF_OK`, or `RINGBUF_EINVAL` if `cap` is 0 or larger than `RINGBUF_MAX_CAPACITY`, `RINGBUF_ENOMEM` |
| `ringbuf_push(rb, value)` | `RINGBUF_OK`, or `RINGBUF_EFULL` when the buffer is full |
| `ringbuf_pop(rb, &out)` | `RINGBUF_OK`, or `RINGBUF_EEMPTY` when the buffer is empty |
| `ringbuf_peek(rb, &out)` | like `ringbuf_pop` but leaves the element in place |
| `ringbuf_count(rb)` | number of stored elements |
| `ringbuf_is_full(rb)`, `ringbuf_is_empty(rb)` | 0 or 1 |
| `ringbuf_free(rb)` | releases the storage |

Layout: `include/ringbuf.h` (API), `src/ringbuf.c` (implementation), `src/demo.c` (demo
program), `tests/test_rb.c` (unit tests).

Build the demo with `make` (binary `build/demo`) and run the tests with `make test`.
