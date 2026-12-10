#ifndef RB_H
#define RB_H

#include <stddef.h>

#define RB_MAX_CAPACITY 4096

#define RB_OK 0
#define RB_EFULL (-1)
#define RB_EEMPTY (-2)
#define RB_EINVAL (-3)
#define RB_ENOMEM (-4)

typedef struct {
    int *data;
    size_t cap;
    size_t head; /* index of the oldest element */
    size_t len;
} rb_t;

int rb_init(rb_t *rb, size_t cap);
void rb_free(rb_t *rb);
int rb_push(rb_t *rb, int value);
int rb_pop(rb_t *rb, int *out);
int rb_peek(const rb_t *rb, int *out);
size_t rb_count(const rb_t *rb);
int rb_is_full(const rb_t *rb);
int rb_is_empty(const rb_t *rb);

#endif /* RB_H */
