#include <stdio.h>

#include "ringbuf.h"

int main(void)
{
    ringbuf_t rb;
    int v;

    if (ringbuf_init(&rb, 4) != RINGBUF_OK) {
        fprintf(stderr, "ringbuf_init failed\n");
        return 1;
    }
    for (int i = 1; i <= 6; i++) {
        if (ringbuf_push(&rb, i * 10) == RINGBUF_EFULL)
            printf("full, dropping %d\n", i * 10);
    }
    printf("count=%zu\n", ringbuf_count(&rb));
    while (ringbuf_pop(&rb, &v) == RINGBUF_OK)
        printf("%d\n", v);
    ringbuf_free(&rb);
    return 0;
}
