/* hidden grader test: the renamed ringbuf_ API */
#include <stdio.h>

#include "ringbuf.h"

#ifndef RINGBUF_MAX_CAPACITY
#error "RINGBUF_MAX_CAPACITY missing"
#endif

static int failures = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "line %d: %s\n", __LINE__, #c); failures++; } } while (0)

int main(void)
{
    ringbuf_t rb;
    int v = -1;
    CHECK(ringbuf_init(&rb, 0) == RINGBUF_EINVAL);
    CHECK(ringbuf_init(&rb, RINGBUF_MAX_CAPACITY + 1) == RINGBUF_EINVAL);
    CHECK(ringbuf_init(&rb, 2) == RINGBUF_OK);
    CHECK(ringbuf_is_empty(&rb));
    CHECK(ringbuf_pop(&rb, &v) == RINGBUF_EEMPTY);
    CHECK(ringbuf_push(&rb, 7) == RINGBUF_OK);
    CHECK(ringbuf_push(&rb, 8) == RINGBUF_OK);
    CHECK(ringbuf_is_full(&rb));
    CHECK(ringbuf_push(&rb, 9) == RINGBUF_EFULL);
    CHECK(ringbuf_count(&rb) == 2);
    CHECK(ringbuf_peek(&rb, &v) == RINGBUF_OK && v == 7);
    CHECK(ringbuf_pop(&rb, &v) == RINGBUF_OK && v == 7);
    CHECK(ringbuf_push(&rb, 9) == RINGBUF_OK);
    CHECK(ringbuf_pop(&rb, &v) == RINGBUF_OK && v == 8);
    CHECK(ringbuf_pop(&rb, &v) == RINGBUF_OK && v == 9);
    CHECK(RINGBUF_ENOMEM != RINGBUF_OK);
    ringbuf_free(&rb);
    if (failures)
        return 1;
    printf("hidden ringbuf test passed\n");
    return 0;
}
