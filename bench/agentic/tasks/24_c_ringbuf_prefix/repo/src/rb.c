#include <stdlib.h>

#include "rb.h"

/* physical index of the i-th logical element */
static size_t rb_index(const rb_t *rb, size_t i)
{
    return (rb->head + i) % rb->cap;
}

int rb_init(rb_t *rb, size_t cap)
{
    if (cap == 0 || cap > RB_MAX_CAPACITY)
        return RB_EINVAL;
    rb->data = malloc(cap * sizeof(int));
    if (!rb->data)
        return RB_ENOMEM;
    rb->cap = cap;
    rb->head = 0;
    rb->len = 0;
    return RB_OK;
}

void rb_free(rb_t *rb)
{
    free(rb->data);
    rb->data = NULL;
    rb->cap = rb->head = rb->len = 0;
}

int rb_push(rb_t *rb, int value)
{
    if (rb_is_full(rb))
        return RB_EFULL;
    rb->data[rb_index(rb, rb->len)] = value;
    rb->len++;
    return RB_OK;
}

int rb_pop(rb_t *rb, int *out)
{
    int rc = rb_peek(rb, out);
    if (rc != RB_OK)
        return rc;
    rb->head = rb_index(rb, 1);
    rb->len--;
    return RB_OK;
}

int rb_peek(const rb_t *rb, int *out)
{
    if (rb_is_empty(rb))
        return RB_EEMPTY;
    *out = rb->data[rb->head];
    return RB_OK;
}

size_t rb_count(const rb_t *rb)
{
    return rb->len;
}

int rb_is_full(const rb_t *rb)
{
    return rb->len == rb->cap;
}

int rb_is_empty(const rb_t *rb)
{
    return rb->len == 0;
}
