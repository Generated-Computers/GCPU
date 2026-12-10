#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "ht.h"

#define INITIAL_CAP 16

enum { SLOT_EMPTY = 0, SLOT_USED, SLOT_DELETED };

struct slot {
    char *key;      /* owned copy */
    long value;
    unsigned char state;
};

struct ht {
    struct slot *slots;
    size_t cap;    /* always a power of two */
    size_t len;    /* live keys */
    size_t used;   /* live keys + deleted slots */
};

/* FNV-1a */
static size_t hash_str(const char *s)
{
    uint64_t h = 14695981039346656037ULL;

    while (*s) {
        h ^= (unsigned char)*s++;
        h *= 1099511628211ULL;
    }
    return (size_t)h;
}

ht_t *ht_new(void)
{
    ht_t *t = malloc(sizeof *t);

    if (t == NULL)
        return NULL;
    t->slots = calloc(INITIAL_CAP, sizeof *t->slots);
    if (t->slots == NULL) {
        free(t);
        return NULL;
    }
    t->cap = INITIAL_CAP;
    t->len = 0;
    t->used = 0;
    return t;
}

void ht_free(ht_t *t)
{
    size_t i;

    if (t == NULL)
        return;
    for (i = 0; i < t->cap; i++)
        if (t->slots[i].state == SLOT_USED)
            free(t->slots[i].key);
    free(t->slots);
    free(t);
}

/* Probes for key. Returns the index of its slot and sets *found = 1, or returns the index of the
   empty slot that ends the probe sequence (where the key would be inserted) and sets *found = 0. */
static size_t find_slot(const ht_t *t, const char *key, int *found)
{
    size_t mask = t->cap - 1;
    size_t i = hash_str(key) & mask;

    while (t->slots[i].state != SLOT_EMPTY) {
        if (t->slots[i].state == SLOT_USED && strcmp(t->slots[i].key, key) == 0) {
            *found = 1;
            return i;
        }
        i = (i + 1) & mask;
    }
    *found = 0;
    return i;
}

static int grow(ht_t *t)
{
    size_t newcap = t->cap * 2;
    size_t mask = newcap - 1;
    struct slot *ns = calloc(newcap, sizeof *ns);
    size_t j;

    if (ns == NULL)
        return -1;
    for (j = 0; j < t->cap; j++) {
        struct slot *s = &t->slots[j];
        size_t i;

        if (s->state != SLOT_USED)
            continue;
        i = hash_str(s->key) & mask;
        while (ns[i].state == SLOT_USED)
            i = (i + 1) & mask;
        ns[i] = *s;
    }
    free(t->slots);
    t->slots = ns;
    t->cap = newcap;
    t->used = t->len;
    return 0;
}

/* Returns the slot of key, inserting it with value 0 if missing; NULL if out of memory. */
static struct slot *lookup_or_insert(ht_t *t, const char *key)
{
    int found;
    size_t i = find_slot(t, key, &found);

    if (!found) {
        struct slot *s = &t->slots[i];
        char *copy = strdup(key);

        if (copy == NULL)
            return NULL;
        s->key = copy;
        s->value = 0;
        s->state = SLOT_USED;
        t->len++;
        t->used++;
        if (t->used * 10 > t->cap * 7) {
            if (grow(t) != 0)
                return NULL;
            i = find_slot(t, key, &found);
        }
    }
    return &t->slots[i];
}

int ht_put(ht_t *t, const char *key, long value)
{
    struct slot *s = lookup_or_insert(t, key);

    if (s == NULL)
        return -1;
    s->value = value;
    return 0;
}

long ht_inc(ht_t *t, const char *key, long delta)
{
    struct slot *s = lookup_or_insert(t, key);

    if (s == NULL)
        abort();
    s->value += delta;
    return s->value;
}

long *ht_get(const ht_t *t, const char *key)
{
    int found;
    size_t i = find_slot(t, key, &found);

    return found ? &t->slots[i].value : NULL;
}

int ht_del(ht_t *t, const char *key)
{
    int found;
    size_t i = find_slot(t, key, &found);

    if (!found)
        return 0;
    /* leave a tombstone: the slot stays occupied for probing, so keys after it remain reachable */
    free(t->slots[i].key);
    t->slots[i].key = NULL;
    t->slots[i].state = SLOT_DELETED;
    t->len--;
    return 1;
}

size_t ht_len(const ht_t *t)
{
    return t->len;
}

int ht_next(const ht_t *t, size_t *pos, ht_entry_t *out)
{
    while (*pos < t->cap) {
        const struct slot *s = &t->slots[(*pos)++];

        if (s->state == SLOT_USED) {
            out->key = s->key;
            out->value = s->value;
            return 1;
        }
    }
    return 0;
}
