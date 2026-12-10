#ifndef WCOUNT_HT_H
#define WCOUNT_HT_H

#include <stddef.h>

/*
 * ht - a string -> long hash table (open addressing, linear probing).
 *
 * Contract:
 * - Keys are NUL-terminated strings compared with strcmp. ht_put() and ht_inc() store their own copy
 *   of the key: the caller keeps ownership of the string it passes in and may overwrite or free it
 *   right after the call. The table frees its copies in ht_del() and ht_free().
 * - The capacity is always a power of two (initially 16). After an insertion, when more than 70% of
 *   the slots are occupied (live keys plus deleted slots), the table doubles its capacity.
 * - Deleting a key never makes another key unreachable: every key that was put and not deleted can be
 *   found with ht_get(), whatever happened before (growth, deletions, re-insertions).
 * - ht_len() is the number of live keys; ht_next() visits every live key exactly once.
 */
typedef struct ht ht_t;

typedef struct {
    const char *key;   /* owned by the table */
    long value;
} ht_entry_t;

ht_t *ht_new(void);
void ht_free(ht_t *t);

/* Sets key to value, inserting the key if it is missing. Returns 0, or -1 if out of memory. */
int ht_put(ht_t *t, const char *key, long value);

/* Adds delta to the value of key (a missing key starts at 0) and returns the new value. */
long ht_inc(ht_t *t, const char *key, long delta);

/* Returns a pointer to the value of key, or NULL if key is not in the table. The pointer is valid
   until the next ht_put/ht_inc/ht_del on the table. */
long *ht_get(const ht_t *t, const char *key);

/* Removes key. Returns 1 if it was in the table, 0 if not. */
int ht_del(ht_t *t, const char *key);

/* Number of live keys. */
size_t ht_len(const ht_t *t);

/* Iteration: set *pos = 0, then call until it returns 0. Each call that returns 1 stores the next
   live entry in *out. The table must not be modified while iterating; the order is unspecified. */
int ht_next(const ht_t *t, size_t *pos, ht_entry_t *out);

#endif
