/* Unit tests for the hash table; run with `make test`. */
#include <stdio.h>
#include <string.h>

#include "ht.h"

static int failures;

#define CHECK(cond, ...)                         \
    do {                                         \
        if (!(cond)) {                           \
            printf("FAIL %s: ", __func__);       \
            printf(__VA_ARGS__);                 \
            printf("\n");                        \
            failures++;                          \
        }                                        \
    } while (0)

static void test_put_get(void)
{
    ht_t *t = ht_new();
    long *v;

    CHECK(ht_put(t, "apple", 3) == 0, "ht_put failed");
    CHECK(ht_put(t, "pear", 5) == 0, "ht_put failed");
    v = ht_get(t, "apple");
    CHECK(v != NULL && *v == 3, "apple should be 3");
    CHECK(ht_put(t, "apple", 7) == 0, "ht_put failed");
    v = ht_get(t, "apple");
    CHECK(v != NULL && *v == 7, "apple should be 7 after overwrite");
    CHECK(ht_get(t, "plum") == NULL, "plum should be missing");
    CHECK(ht_len(t) == 2, "len should be 2, got %zu", ht_len(t));
    ht_free(t);
}

static void test_inc(void)
{
    ht_t *t = ht_new();

    CHECK(ht_inc(t, "x", 1) == 1, "first inc should give 1");
    CHECK(ht_inc(t, "x", 2) == 3, "second inc should give 3");
    CHECK(ht_inc(t, "y", -4) == -4, "inc of a missing key starts at 0");
    CHECK(ht_len(t) == 2, "len should be 2, got %zu", ht_len(t));
    ht_free(t);
}

static void test_delete(void)
{
    ht_t *t = ht_new();

    ht_put(t, "a", 1);
    ht_put(t, "b", 2);
    CHECK(ht_del(t, "a") == 1, "deleting a present key returns 1");
    CHECK(ht_del(t, "a") == 0, "deleting a missing key returns 0");
    CHECK(ht_get(t, "a") == NULL, "a should be gone");
    CHECK(ht_get(t, "b") != NULL && *ht_get(t, "b") == 2, "b should still be 2");
    CHECK(ht_len(t) == 1, "len should be 1, got %zu", ht_len(t));
    ht_free(t);
}

static void test_delete_keeps_others(void)
{
    static const char *keys[] = { "red", "green", "blue", "cyan", "magenta", "yellow", "black", "white", "grey", "pink" };
    int nkeys = (int)(sizeof keys / sizeof keys[0]);

    for (int d = 0; d < nkeys; d++) {
        ht_t *t = ht_new();

        for (int i = 0; i < nkeys; i++)
            ht_put(t, keys[i], i);
        ht_del(t, keys[d]);
        for (int i = 0; i < nkeys; i++) {
            long *v = ht_get(t, keys[i]);

            if (i == d)
                CHECK(v == NULL, "%s should be deleted", keys[i]);
            else
                CHECK(v != NULL && *v == i, "after deleting %s, %s is not found", keys[d], keys[i]);
        }
        ht_free(t);
    }
}

static void test_iterate(void)
{
    ht_t *t = ht_new();
    ht_entry_t e;
    size_t pos = 0;
    long sum = 0;
    int n = 0;

    ht_put(t, "one", 1);
    ht_put(t, "two", 2);
    ht_put(t, "three", 3);
    while (ht_next(t, &pos, &e)) {
        sum += e.value;
        n++;
    }
    CHECK(n == 3 && sum == 6, "iteration saw %d entries, sum %ld", n, sum);
    ht_free(t);
}

int main(void)
{
    test_put_get();
    test_inc();
    test_delete();
    test_delete_keeps_others();
    test_iterate();
    if (failures) {
        printf("%d check(s) failed\n", failures);
        return 1;
    }
    printf("test_ht: all tests passed\n");
    return 0;
}
