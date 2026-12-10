#include <stdio.h>
#include <stdlib.h>

#include "ringbuf.h"

static int failures = 0;

#define CHECK(cond)                                                    \
    do {                                                               \
        if (!(cond)) {                                                 \
            fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__,     \
                    __LINE__, #cond);                                  \
            failures++;                                                \
        }                                                              \
    } while (0)

static void test_init(void)
{
    ringbuf_t rb;
    CHECK(ringbuf_init(&rb, 0) == RINGBUF_EINVAL);
    CHECK(ringbuf_init(&rb, RINGBUF_MAX_CAPACITY + 1) == RINGBUF_EINVAL);
    CHECK(ringbuf_init(&rb, 3) == RINGBUF_OK);
    CHECK(ringbuf_is_empty(&rb) && !ringbuf_is_full(&rb));
    ringbuf_free(&rb);
}

static void test_fifo_and_wraparound(void)
{
    ringbuf_t rb;
    int v = 0;
    CHECK(ringbuf_init(&rb, 3) == RINGBUF_OK);
    CHECK(ringbuf_push(&rb, 1) == RINGBUF_OK);
    CHECK(ringbuf_push(&rb, 2) == RINGBUF_OK);
    CHECK(ringbuf_push(&rb, 3) == RINGBUF_OK);
    CHECK(ringbuf_push(&rb, 4) == RINGBUF_EFULL);
    CHECK(ringbuf_pop(&rb, &v) == RINGBUF_OK && v == 1);
    CHECK(ringbuf_push(&rb, 4) == RINGBUF_OK);
    CHECK(ringbuf_count(&rb) == 3);
    CHECK(ringbuf_peek(&rb, &v) == RINGBUF_OK && v == 2);
    CHECK(ringbuf_pop(&rb, &v) == RINGBUF_OK && v == 2);
    CHECK(ringbuf_pop(&rb, &v) == RINGBUF_OK && v == 3);
    CHECK(ringbuf_pop(&rb, &v) == RINGBUF_OK && v == 4);
    CHECK(ringbuf_pop(&rb, &v) == RINGBUF_EEMPTY);
    ringbuf_free(&rb);
}

int main(void)
{
    test_init();
    test_fifo_and_wraparound();
    if (failures) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    printf("all ringbuf tests passed\n");
    return 0;
}
