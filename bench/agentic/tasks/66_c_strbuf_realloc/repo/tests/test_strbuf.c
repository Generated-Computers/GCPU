/* Unit tests for strbuf (run with `make test`). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "strbuf.h"

static int failures;

#define CHECK(cond)                                                                    \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond);   \
            failures++;                                                                \
        }                                                                              \
    } while (0)

static void check_invariants(const strbuf *sb)
{
    if (sb->cap == 0) {
        CHECK(sb->data == NULL);
        CHECK(sb->len == 0);
    } else {
        CHECK(sb->len < sb->cap);
        CHECK(sb->data[sb->len] == '\0');
    }
}

static void test_empty(void)
{
    strbuf sb;
    sb_init(&sb);
    check_invariants(&sb);
    char *s = sb_detach(&sb);
    CHECK(s != NULL && strcmp(s, "") == 0);
    free(s);
}

static void test_small_appends(void)
{
    strbuf sb;
    sb_init(&sb);
    CHECK(sb_append(&sb, "hello") == 0);
    CHECK(sb_putc(&sb, ',') == 0);
    CHECK(sb_appendn(&sb, " world!!!", 6) == 0);
    CHECK(sb.len == 12);
    CHECK(strcmp(sb.data, "hello, world") == 0);
    check_invariants(&sb);
    sb_free(&sb);
    check_invariants(&sb);
}

static void test_appendf_small(void)
{
    strbuf sb;
    sb_init(&sb);
    CHECK(sb_append(&sb, "n=") == 0);
    CHECK(sb_appendf(&sb, "%d-%s", 42, "x") == 0);
    CHECK(strcmp(sb.data, "n=42-x") == 0);
    check_invariants(&sb);
    sb_free(&sb);
}

static void test_exact_fit(void)
{
    strbuf sb;
    sb_init(&sb);
    CHECK(sb_append(&sb, "0123456789abcdef") == 0); /* 16 characters */
    CHECK(sb.len == 16);
    check_invariants(&sb);
    CHECK(strcmp(sb.data, "0123456789abcdef") == 0);
    sb_free(&sb);
}

static void test_large_append(void)
{
    static char big[1000];
    memset(big, 'a', sizeof big - 1);
    strbuf sb;
    sb_init(&sb);
    CHECK(sb_append(&sb, "x") == 0);
    CHECK(sb_append(&sb, big) == 0);
    CHECK(sb.len == 1000);
    check_invariants(&sb);
    CHECK(sb.data[0] == 'x' && sb.data[1] == 'a' && sb.data[999] == 'a');
    sb_free(&sb);
}

static void test_detach(void)
{
    strbuf sb;
    sb_init(&sb);
    CHECK(sb_append(&sb, "abc") == 0);
    char *s = sb_detach(&sb);
    CHECK(strcmp(s, "abc") == 0);
    check_invariants(&sb);
    CHECK(sb_append(&sb, "de") == 0);
    CHECK(strcmp(sb.data, "de") == 0);
    free(s);
    sb_free(&sb);
}

int main(void)
{
    test_empty();
    test_small_appends();
    test_appendf_small();
    test_exact_fit();
    test_large_append();
    test_detach();
    if (failures) {
        fprintf(stderr, "test_strbuf: %d check(s) failed\n", failures);
        return 1;
    }
    printf("test_strbuf: all tests passed\n");
    return 0;
}
