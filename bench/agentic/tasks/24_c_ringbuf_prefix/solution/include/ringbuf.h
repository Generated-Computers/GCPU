#ifndef RINGBUF_H
#define RINGBUF_H

#include <stddef.h>

#define RINGBUF_MAX_CAPACITY 4096

#define RINGBUF_OK 0
#define RINGBUF_EFULL (-1)
#define RINGBUF_EEMPTY (-2)
#define RINGBUF_EINVAL (-3)
#define RINGBUF_ENOMEM (-4)

typedef struct {
    int *data;
    size_t cap;
    size_t head; /* index of the oldest element */
    size_t len;
} ringbuf_t;

int ringbuf_init(ringbuf_t *rb, size_t cap);
void ringbuf_free(ringbuf_t *rb);
int ringbuf_push(ringbuf_t *rb, int value);
int ringbuf_pop(ringbuf_t *rb, int *out);
int ringbuf_peek(const ringbuf_t *rb, int *out);
size_t ringbuf_count(const ringbuf_t *rb);
int ringbuf_is_full(const ringbuf_t *rb);
int ringbuf_is_empty(const ringbuf_t *rb);

#endif /* RINGBUF_H */
