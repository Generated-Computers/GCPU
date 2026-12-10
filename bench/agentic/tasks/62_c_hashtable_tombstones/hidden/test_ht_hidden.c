/* hidden hash table tests: key ownership, growth, deletions (tombstones), randomized model check */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ht.h"

static int failures;

#define FAILF(...)                                   \
    do {                                             \
        printf("FAIL: ");                            \
        printf(__VA_ARGS__);                         \
        printf("\n");                                \
        if (++failures >= 8)                         \
            exit(1);                                 \
    } while (0)

static unsigned long long rng_state = 0x9E3779B97F4A7C15ULL;

static unsigned rnd(void)
{
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (unsigned)(rng_state >> 33);
}

/* one shared buffer for every key handed to the table: the table must copy keys */
static char kbuf[64];

static const char *key(int k)
{
    snprintf(kbuf, sizeof kbuf, "w%d-%c", k, 'a' + k % 26);
    return kbuf;
}

static int key_id(const char *s)
{
    return atoi(s + 1);
}

static void test_key_copy(void)
{
    ht_t *t = ht_new();
    char buf[32];
    char *heap;
    long *v;

    strcpy(buf, "alpha");
    ht_put(t, buf, 1);
    strcpy(buf, "beta");
    ht_inc(t, buf, 2);
    strcpy(buf, "zzzzzzzz");
    heap = malloc(16);
    strcpy(heap, "gamma");
    ht_put(t, heap, 3);
    free(heap);
    heap = malloc(16);
    strcpy(heap, "xxxxxxxx");
    v = ht_get(t, "alpha");
    if (v == NULL || *v != 1)
        FAILF("key put from a buffer that was overwritten afterwards is lost (ht_put must copy the key)");
    v = ht_get(t, "beta");
    if (v == NULL || *v != 2)
        FAILF("key added with ht_inc from a reused buffer is lost (ht_inc must copy the key)");
    v = ht_get(t, "gamma");
    if (v == NULL || *v != 3)
        FAILF("key put from a heap string that was freed afterwards is lost");
    if (ht_get(t, "zzzzzzzz") != NULL || ht_get(t, "xxxxxxxx") != NULL)
        FAILF("table contains a key that was never put (it keeps the caller's pointer)");
    if (ht_len(t) != 3)
        FAILF("len %zu, want 3", ht_len(t));
    free(heap);
    ht_free(t);
}

static void verify(ht_t *t, const int *present, const long *value, int nkeys, const char *when)
{
    size_t live = 0, pos = 0, seen_n = 0;
    ht_entry_t e;
    char *seen = calloc(nkeys, 1);

    for (int k = 0; k < nkeys; k++) {
        long *v = ht_get(t, key(k));

        if (present[k]) {
            live++;
            if (v == NULL) {
                FAILF("%s: key %s is in the table but ht_get returns NULL", when, key(k));
            } else if (*v != value[k]) {
                FAILF("%s: key %s has value %ld, want %ld", when, key(k), *v, value[k]);
            }
        } else if (v != NULL) {
            FAILF("%s: deleted/never-added key %s is found", when, key(k));
        }
    }
    if (ht_len(t) != live)
        FAILF("%s: ht_len is %zu, want %zu", when, ht_len(t), live);
    while (ht_next(t, &pos, &e)) {
        int k = key_id(e.key);

        seen_n++;
        if (k < 0 || k >= nkeys || strcmp(e.key, key(k)) != 0) {
            FAILF("%s: iteration returned a corrupted key '%.20s'", when, e.key);
            continue;
        }
        if (!present[k])
            FAILF("%s: iteration returned deleted key %s", when, e.key);
        else if (seen[k])
            FAILF("%s: iteration returned key %s twice", when, e.key);
        else if (e.value != value[k])
            FAILF("%s: iteration value for %s is %ld, want %ld", when, e.key, e.value, value[k]);
        seen[k] = 1;
    }
    if (seen_n != live)
        FAILF("%s: iteration visited %zu entries, want %zu", when, seen_n, live);
    free(seen);
}

static void test_growth(void)
{
    enum { N = 20000 };
    static int present[N];
    static long value[N];
    ht_t *t = ht_new();

    for (int k = 0; k < N; k++) {
        ht_put(t, key(k), k * 3L);
        present[k] = 1;
        value[k] = k * 3L;
    }
    verify(t, present, value, N, "after inserting 20000 keys");
    for (int k = 0; k < N; k += 2) {
        ht_inc(t, key(k), 5);
        value[k] += 5;
    }
    verify(t, present, value, N, "after incrementing every other key");
    ht_free(t);
}

static void test_delete_chains(void)
{
    enum { N = 3000 };
    static int present[N];
    static long value[N];
    ht_t *t = ht_new();

    for (int k = 0; k < N; k++) {
        ht_put(t, key(k), k);
        present[k] = 1;
        value[k] = k;
    }
    for (int k = 0; k < N; k += 3) {
        if (ht_del(t, key(k)) != 1)
            FAILF("ht_del(%s) did not return 1", key(k));
        present[k] = 0;
    }
    verify(t, present, value, N, "after deleting every third key");
    for (int k = 0; k < N; k += 3) {
        if (ht_del(t, key(k)) != 0)
            FAILF("second ht_del(%s) did not return 0", key(k));
    }
    for (int k = 0; k < N; k += 6) {
        ht_put(t, key(k), -k);
        present[k] = 1;
        value[k] = -k;
    }
    verify(t, present, value, N, "after re-inserting some deleted keys");
    for (int k = 0; k < N; k++) {
        ht_del(t, key(k));
        present[k] = 0;
    }
    verify(t, present, value, N, "after deleting everything");
    for (int k = 0; k < N; k++) {
        ht_inc(t, key(k), 2);
        present[k] = 1;
        value[k] = 2;
    }
    verify(t, present, value, N, "after re-adding everything");
    ht_free(t);
}

static void test_random(void)
{
    enum { N = 2500, OPS = 300000 };
    static int present[N];
    static long value[N];
    ht_t *t = ht_new();

    for (int i = 0; i < OPS; i++) {
        int k = (int)(rnd() % N);
        unsigned op = rnd() % 10;
        long *v;

        if (op < 3) {
            long x = (long)(rnd() % 1000);

            ht_put(t, key(k), x);
            present[k] = 1;
            value[k] = x;
        } else if (op < 5) {
            long got = ht_inc(t, key(k), 1);

            value[k] = present[k] ? value[k] + 1 : 1;
            present[k] = 1;
            if (got != value[k])
                FAILF("op %d: ht_inc(%s) returned %ld, want %ld", i, key(k), got, value[k]);
        } else if (op < 8) {
            int r = ht_del(t, key(k));

            if (r != present[k])
                FAILF("op %d: ht_del(%s) returned %d, want %d", i, key(k), r, present[k]);
            present[k] = 0;
        } else {
            v = ht_get(t, key(k));
            if (present[k] && (v == NULL || *v != value[k]))
                FAILF("op %d: ht_get(%s) wrong (missing or stale value)", i, key(k));
            if (!present[k] && v != NULL)
                FAILF("op %d: ht_get(%s) finds a deleted key", i, key(k));
        }
        if (i % 50000 == 49999)
            verify(t, present, value, N, "randomized operations");
    }
    verify(t, present, value, N, "end of randomized operations");
    ht_free(t);
}

int main(void)
{
    test_key_copy();
    test_growth();
    test_delete_chains();
    test_random();
    if (failures) {
        printf("%d check(s) failed\n", failures);
        return 1;
    }
    printf("hidden ht tests passed\n");
    return 0;
}
