#include <stdlib.h>

#include "ringbuf.h"

/* physical index of the i-th logical element */
static size_t ringbuf_index(const ringbuf_t *rb, size_t i)
{
    return (rb->head + i) % rb->cap;
}

int ringbuf_init(ringbuf_t *rb, size_t cap)
{
    if (cap == 0 || cap > RINGBUF_MAX_CAPACITY)
        return RINGBUF_EINVAL;
    rb->data = malloc(cap * sizeof(int));
    if (!rb->data)
        return RINGBUF_ENOMEM;
    rb->cap = cap;
    rb->head = 0;
    rb->len = 0;
    return RINGBUF_OK;
}

void ringbuf_free(ringbuf_t *rb)
{
    free(rb->data);
    rb->data = NULL;
    rb->cap = rb->head = rb->len = 0;
}

int ringbuf_push(ringbuf_t *rb, int value)
{
    if (ringbuf_is_full(rb))
        return RINGBUF_EFULL;
    rb->data[ringbuf_index(rb, rb->len)] = value;
    rb->len++;
    return RINGBUF_OK;
}

int ringbuf_pop(ringbuf_t *rb, int *out)
{
    int rc = ringbuf_peek(rb, out);
    if (rc != RINGBUF_OK)
        return rc;
    rb->head = ringbuf_index(rb, 1);
    rb->len--;
    return RINGBUF_OK;
}

int ringbuf_peek(const ringbuf_t *rb, int *out)
{
    if (ringbuf_is_empty(rb))
        return RINGBUF_EEMPTY;
    *out = rb->data[rb->head];
    return RINGBUF_OK;
}

size_t ringbuf_count(const ringbuf_t *rb)
{
    return rb->len;
}

int ringbuf_is_full(const ringbuf_t *rb)
{
    return rb->len == rb->cap;
}

int ringbuf_is_empty(const ringbuf_t *rb)
{
    return rb->len == 0;
}
