#include <stdio.h>
#include <stdlib.h>

#include "rb.h"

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
    rb_t rb;
    CHECK(rb_init(&rb, 0) == RB_EINVAL);
    CHECK(rb_init(&rb, RB_MAX_CAPACITY + 1) == RB_EINVAL);
    CHECK(rb_init(&rb, 3) == RB_OK);
    CHECK(rb_is_empty(&rb) && !rb_is_full(&rb));
    rb_free(&rb);
}

static void test_fifo_and_wraparound(void)
{
    rb_t rb;
    int v = 0;
    CHECK(rb_init(&rb, 3) == RB_OK);
    CHECK(rb_push(&rb, 1) == RB_OK);
    CHECK(rb_push(&rb, 2) == RB_OK);
    CHECK(rb_push(&rb, 3) == RB_OK);
    CHECK(rb_push(&rb, 4) == RB_EFULL);
    CHECK(rb_pop(&rb, &v) == RB_OK && v == 1);
    CHECK(rb_push(&rb, 4) == RB_OK);
    CHECK(rb_count(&rb) == 3);
    CHECK(rb_peek(&rb, &v) == RB_OK && v == 2);
    CHECK(rb_pop(&rb, &v) == RB_OK && v == 2);
    CHECK(rb_pop(&rb, &v) == RB_OK && v == 3);
    CHECK(rb_pop(&rb, &v) == RB_OK && v == 4);
    CHECK(rb_pop(&rb, &v) == RB_EEMPTY);
    rb_free(&rb);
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
