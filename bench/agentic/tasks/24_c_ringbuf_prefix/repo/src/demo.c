#include <stdio.h>

#include "rb.h"

int main(void)
{
    rb_t rb;
    int v;

    if (rb_init(&rb, 4) != RB_OK) {
        fprintf(stderr, "rb_init failed\n");
        return 1;
    }
    for (int i = 1; i <= 6; i++) {
        if (rb_push(&rb, i * 10) == RB_EFULL)
            printf("full, dropping %d\n", i * 10);
    }
    printf("count=%zu\n", rb_count(&rb));
    while (rb_pop(&rb, &v) == RB_OK)
        printf("%d\n", v);
    rb_free(&rb);
    return 0;
}
